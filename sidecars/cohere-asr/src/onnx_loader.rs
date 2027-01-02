//! Minimal zero-dependency ONNX protobuf parser and weight loader for Cohere Transcribe 2B / Nano.

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::io::Seek;
use std::io::SeekFrom;
use std::path::Path;

use anyhow::bail;
use anyhow::ensure;
use anyhow::Context;
use anyhow::Result;

const TENSOR_FLOAT: u64 = 1;
const TENSOR_UINT8: u64 = 2;
const TENSOR_FLOAT16: u64 = 10;

const ATTR_FLOAT: u64 = 1;
const ATTR_INT: u64 = 2;
const ATTR_STRING: u64 = 3;
const ATTR_TENSOR: u64 = 4;
const ATTR_INTS: u64 = 7;

/// Quantized 4-bit block-wise weight matrix (`com.microsoft:MatMulNBits`).
#[derive(Clone, Debug)]
pub struct Q4Weight {
    /// Packed 4-bit unsigned weights, layout `[n, n_blocks, block_size / 2]`.
    pub q4: Vec<u8>,
    /// Per-block floating-point scales, layout `[n, n_blocks]`.
    pub scales: Vec<f32>,
    /// Optional packed 4-bit zero-points, layout `[n, (n_blocks + 1) / 2]` (low nibble = even block).
    pub zp: Option<Vec<u8>>,
    /// Input feature dimension (`K`).
    pub k: usize,
    /// Output feature dimension (`N`).
    pub n: usize,
    /// Quantization block size along `K` (32 for encoder, 64 for decoder).
    pub block_size: usize,
}

/// Dense float32 convolution weight and bias.
#[derive(Clone, Debug)]
pub struct ConvWeight {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub dims: Vec<usize>,
}

/// One Conformer encoder block.
#[derive(Clone, Debug)]
pub struct EncoderLayerWeights {
    pub norm_ff1: Vec<f32>,
    pub ff1_gate: Q4Weight,
    pub ff1_gate_bias: Vec<f32>,
    pub ff1_up: Q4Weight,
    pub ff1_up_bias: Vec<f32>,
    pub ff1_down: Q4Weight,
    pub ff1_down_bias: Vec<f32>,

    pub norm_self_att: Vec<f32>,
    pub q_proj: Q4Weight,
    pub q_norm: Vec<f32>,
    pub k_proj: Q4Weight,
    pub k_norm: Vec<f32>,
    pub v_proj: Q4Weight,
    pub o_proj: Q4Weight,
    pub o_bias: Vec<f32>,

    pub norm_conv: Vec<f32>,
    pub pw_conv1: Q4Weight,
    pub pw_conv1_bias: Vec<f32>,
    pub dw_conv: ConvWeight,
    pub pw_conv2: Q4Weight,
    pub pw_conv2_bias: Vec<f32>,

    pub norm_ff2: Vec<f32>,
    pub ff2_gate: Q4Weight,
    pub ff2_gate_bias: Vec<f32>,
    pub ff2_up: Q4Weight,
    pub ff2_up_bias: Vec<f32>,
    pub ff2_down: Q4Weight,
    pub ff2_down_bias: Vec<f32>,
}

/// All weights and topology metadata parsed from `encoder.onnx` (+ `.data`).
#[derive(Clone, Debug)]
pub struct EncoderWeights {
    pub d_enc: usize,
    pub d_ff: usize,
    pub enc_heads: usize,
    pub enc_head_dim: usize,
    pub attn_scale: f32,
    pub sub_channels: usize,
    pub conv_kernel: usize,
    pub rms_eps: f32,
    pub inv_freq: Vec<f32>,

    pub sub_conv0: ConvWeight,
    pub sub_conv2: ConvWeight,
    pub sub_conv3: ConvWeight,
    pub sub_conv5: ConvWeight,
    pub sub_conv6: ConvWeight,
    pub sub_linear: Q4Weight,
    pub sub_linear_bias: Vec<f32>,

    pub layers: Vec<EncoderLayerWeights>,
    pub out_norm: Vec<f32>,
    pub proj_linear: Q4Weight,
    pub proj_linear_bias: Option<Vec<f32>>,

    pub cross_k_proj: Vec<Q4Weight>,
    pub cross_k_norm: Vec<Vec<f32>>,
    pub cross_v_proj: Vec<Q4Weight>,
    pub d_dec: usize,
    pub cross_heads: usize,
    pub dec_head_dim: usize,
}

/// One autoregressive decoder block.
#[derive(Clone, Debug)]
pub struct DecoderLayerWeights {
    pub ln1: Vec<f32>,
    pub q: Q4Weight,
    pub qn: Vec<f32>,
    pub k: Q4Weight,
    pub kn: Vec<f32>,
    pub v: Q4Weight,
    pub o: Q4Weight,

    pub ln2: Vec<f32>,
    pub cq: Q4Weight,
    pub cqn: Vec<f32>,
    pub co: Q4Weight,

    pub ln3: Vec<f32>,
    pub gate: Q4Weight,
    pub up: Q4Weight,
    pub down: Q4Weight,
}

/// All weights and topology metadata parsed from `decoder.onnx` (+ `.data`).
#[derive(Clone, Debug)]
pub struct DecoderWeights {
    pub vocab: usize,
    pub d_dec: usize,
    pub d_ff: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub cross_heads: usize,
    pub head_dim: usize,
    pub self_scale: f32,
    pub cross_scale: f32,
    pub rms_eps: f32,
    pub emb_block_size: usize,

    pub emb_packed: Vec<u8>,
    pub emb_scales: Vec<f32>,
    /// Unpacked 1-byte-per-block zero points (`[vocab, d_dec / emb_block_size]`).
    pub emb_zp: Vec<u8>,
    pub cos_cache: Vec<f32>,
    pub sin_cache: Vec<f32>,

    pub layers: Vec<DecoderLayerWeights>,
    pub final_norm: Vec<f32>,
    pub lm_head: Q4Weight,
}

#[derive(Clone, Debug, Default)]
struct RawTensor {
    name: String,
    dtype: u64,
    dims: Vec<usize>,
    raw_data: Vec<u8>,
    float_data: Vec<f32>,
    ext_location: Option<String>,
    ext_offset: u64,
    ext_length: Option<u64>,
}

#[derive(Clone, Debug, Default)]
struct RawNode {
    op_type: String,
    name: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    attr_ints: HashMap<String, i64>,
    attr_float: HashMap<String, f32>,
    attr_tensor: HashMap<String, RawTensor>,
}

struct ParsedGraph {
    nodes: Vec<RawNode>,
    inits: BTreeMap<String, RawTensor>,
}

struct ExternalCache<'a> {
    model_dir: &'a Path,
    files: HashMap<String, File>,
}

impl<'a> ExternalCache<'a> {
    fn new(model_dir: &'a Path) -> Self {
        Self {
            model_dir,
            files: HashMap::new(),
        }
    }

    fn read_bytes(&mut self, t: &RawTensor) -> Result<Vec<u8>> {
        if let Some(loc) = &t.ext_location {
            ensure!(
                !loc.contains("..") && !loc.starts_with('/'),
                "unsafe external tensor location `{loc}`"
            );
            let file = match self.files.get_mut(loc) {
                Some(f) => f,
                None => {
                    let p = self.model_dir.join(loc);
                    let f = File::open(&p)
                        .with_context(|| format!("open external data {}", p.display()))?;
                    self.files.entry(loc.clone()).or_insert(f)
                }
            };
            file.seek(SeekFrom::Start(t.ext_offset))?;
            if let Some(len) = t.ext_length {
                let mut buf = vec![0u8; usize::try_from(len).context("tensor length overflow")?];
                file.read_exact(&mut buf)
                    .with_context(|| format!("read external tensor `{}`", t.name))?;
                Ok(buf)
            } else {
                let mut buf = Vec::new();
                file.read_to_end(&mut buf)?;
                Ok(buf)
            }
        } else {
            Ok(t.raw_data.clone())
        }
    }

    fn read_f32(&mut self, t: &RawTensor) -> Result<Vec<f32>> {
        if !t.float_data.is_empty() && t.raw_data.is_empty() && t.ext_location.is_none() {
            return Ok(t.float_data.clone());
        }
        let bytes = self.read_bytes(t)?;
        match t.dtype {
            TENSOR_FLOAT => {
                ensure!(
                    bytes.len() % 4 == 0,
                    "tensor `{}` f32 byte len {} not multiple of 4",
                    t.name,
                    bytes.len()
                );
                Ok(bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect())
            }
            TENSOR_FLOAT16 => {
                ensure!(
                    bytes.len() % 2 == 0,
                    "tensor `{}` f16 byte len {} not multiple of 2",
                    t.name,
                    bytes.len()
                );
                Ok(bytes
                    .chunks_exact(2)
                    .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect())
            }
            other => bail!("tensor `{}`: expected float/f16, got onnx dtype {other}", t.name),
        }
    }

    fn read_u8(&mut self, t: &RawTensor) -> Result<Vec<u8>> {
        ensure!(
            t.dtype == TENSOR_UINT8,
            "tensor `{}`: expected uint8, got onnx dtype {}",
            t.name,
            t.dtype
        );
        self.read_bytes(t)
    }

    fn get_f32(&mut self, inits: &BTreeMap<String, RawTensor>, name: &str) -> Result<Vec<f32>> {
        let t = inits
            .get(name)
            .with_context(|| format!("missing float initializer `{name}`"))?;
        self.read_f32(t)
    }

    fn get_u8(&mut self, inits: &BTreeMap<String, RawTensor>, name: &str) -> Result<Vec<u8>> {
        let t = inits
            .get(name)
            .with_context(|| format!("missing uint8 initializer `{name}`"))?;
        self.read_u8(t)
    }

    fn load_q4(&mut self, inits: &BTreeMap<String, RawTensor>, node: &RawNode) -> Result<Q4Weight> {
        ensure!(
            node.inputs.len() >= 3,
            "MatMulNBits node `{}` has {} inputs",
            node.name,
            node.inputs.len()
        );
        let k = usize::try_from(*node.attr_ints.get("K").with_context(|| {
            format!("MatMulNBits `{}` missing K attr", node.name)
        })?)?;
        let n = usize::try_from(*node.attr_ints.get("N").with_context(|| {
            format!("MatMulNBits `{}` missing N attr", node.name)
        })?)?;
        let block_size = usize::try_from(*node.attr_ints.get("block_size").with_context(|| {
            format!("MatMulNBits `{}` missing block_size attr", node.name)
        })?)?;
        let bits = *node.attr_ints.get("bits").unwrap_or(&4);
        ensure!(bits == 4, "MatMulNBits `{}`: only 4-bit supported, got {bits}", node.name);

        let q4 = self.get_u8(inits, &node.inputs[1])?;
        let scales = self.get_f32(inits, &node.inputs[2])?;
        let zp = if node.inputs.len() >= 4 && !node.inputs[3].is_empty() {
            Some(self.get_u8(inits, &node.inputs[3])?)
        } else {
            None
        };

        let n_blocks = k.div_ceil(block_size);
        ensure!(
            q4.len() == n * n_blocks * (block_size / 2),
            "MatMulNBits `{}` q4 len {} != {} * {} * {}",
            node.name,
            q4.len(),
            n,
            n_blocks,
            block_size / 2
        );
        ensure!(
            scales.len() == n * n_blocks,
            "MatMulNBits `{}` scales len {} != {} * {}",
            node.name,
            scales.len(),
            n,
            n_blocks
        );
        if let Some(ref zp_bytes) = zp {
            let expected = n * n_blocks.div_ceil(2);
            ensure!(
                zp_bytes.len() == expected,
                "MatMulNBits `{}` zp len {} != {expected}",
                node.name,
                zp_bytes.len()
            );
        }

        Ok(Q4Weight {
            q4,
            scales,
            zp,
            k,
            n,
            block_size,
        })
    }

    fn load_conv(&mut self, inits: &BTreeMap<String, RawTensor>, node: &RawNode) -> Result<ConvWeight> {
        ensure!(node.inputs.len() >= 2, "Conv `{}` missing weight input", node.name);
        let wt = inits
            .get(&node.inputs[1])
            .with_context(|| format!("Conv `{}` missing weight `{}`", node.name, node.inputs[1]))?;
        let dims = wt.dims.clone();
        let weight = self.read_f32(wt)?;
        let bias = if node.inputs.len() >= 3 && !node.inputs[2].is_empty() {
            self.get_f32(inits, &node.inputs[2])?
        } else {
            vec![0.0; dims[0]]
        };
        Ok(ConvWeight { weight, bias, dims })
    }
}

/// Parse `encoder.onnx` (+ external `.data`) into structured weights.
pub fn load_encoder_weights(model_dir: &Path) -> Result<EncoderWeights> {
    let path = model_dir.join("encoder.onnx");
    let bytes = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    let graph = parse_onnx_model(&bytes)?;
    let mut cache = ExternalCache::new(model_dir);

    let conv_nodes: Vec<&RawNode> = graph
        .nodes
        .iter()
        .filter(|n| n.op_type == "Conv")
        .collect();
    ensure!(
        conv_nodes.len() >= 6,
        "encoder.onnx expected >= 6 Conv nodes, found {}",
        conv_nodes.len()
    );
    let sub_conv0 = cache.load_conv(&graph.inits, conv_nodes[0])?;
    let sub_conv2 = cache.load_conv(&graph.inits, conv_nodes[1])?;
    let sub_conv3 = cache.load_conv(&graph.inits, conv_nodes[2])?;
    let sub_conv5 = cache.load_conv(&graph.inits, conv_nodes[3])?;
    let sub_conv6 = cache.load_conv(&graph.inits, conv_nodes[4])?;
    let sub_channels = sub_conv0.dims[0];
    let n_enc_layers = conv_nodes.len() - 5;

    let mm_nodes: Vec<&RawNode> = graph
        .nodes
        .iter()
        .filter(|n| n.op_type == "MatMulNBits")
        .collect();
    let sub_lin_node = mm_nodes
        .iter()
        .copied()
        .find(|n| n.name.contains("subsampler/linear"))
        .context("encoder.onnx missing subsampler linear MatMulNBits")?;
    let sub_linear = cache.load_q4(&graph.inits, sub_lin_node)?;
    let sub_linear_bias = cache.get_f32(&graph.inits, "enc.subsampler.linear.bias")?;
    let d_enc = sub_linear.n;

    let inv_freq = extract_const_f32(&graph.nodes, "/rotary_emb/Constant_1")
        .context("encoder.onnx missing RoPE inv_freq constant")?;
    let rms_eps = extract_const_f32(&graph.nodes, "/norm_feed_forward1/Constant_2")
        .and_then(|v| v.first().copied().ok_or_else(|| anyhow::anyhow!("empty eps")))
        .unwrap_or(2.441_406_2e-10);

    // Conformer layers start right after subsampler/linear and have 12 MatMulNBits each.
    let sub_pos = mm_nodes
        .iter()
        .position(|n| n.name == sub_lin_node.name)
        .unwrap();
    let layer_mm_start = sub_pos + 1;
    ensure!(
        mm_nodes.len() >= layer_mm_start + n_enc_layers * 12 + 1,
        "encoder.onnx MatMulNBits count {} too small for {n_enc_layers} layers",
        mm_nodes.len()
    );

    let mut layers = Vec::with_capacity(n_enc_layers);
    for l in 0..n_enc_layers {
        let base = layer_mm_start + l * 12;
        let p = format!("enc.layers.{l}");
        let norm_ff1 = cache.get_f32(&graph.inits, &format!("{p}.norm_feed_forward1.weight"))?;
        let ff1_gate = cache.load_q4(&graph.inits, mm_nodes[base])?;
        let ff1_gate_bias = cache.get_f32(&graph.inits, &format!("{p}.feed_forward1.gate_proj.bias"))?;
        let ff1_up = cache.load_q4(&graph.inits, mm_nodes[base + 1])?;
        let ff1_up_bias = cache.get_f32(&graph.inits, &format!("{p}.feed_forward1.up_proj.bias"))?;
        let ff1_down = cache.load_q4(&graph.inits, mm_nodes[base + 2])?;
        let ff1_down_bias = cache.get_f32(&graph.inits, &format!("{p}.feed_forward1.down_proj.bias"))?;

        let norm_self_att = cache.get_f32(&graph.inits, &format!("{p}.norm_self_att.weight"))?;
        let q_proj = cache.load_q4(&graph.inits, mm_nodes[base + 3])?;
        let q_norm = cache.get_f32(&graph.inits, &format!("{p}.self_attn.q_norm.weight"))?;
        let k_proj = cache.load_q4(&graph.inits, mm_nodes[base + 4])?;
        let k_norm = cache.get_f32(&graph.inits, &format!("{p}.self_attn.k_norm.weight"))?;
        let v_proj = cache.load_q4(&graph.inits, mm_nodes[base + 5])?;
        let o_proj = cache.load_q4(&graph.inits, mm_nodes[base + 6])?;
        let o_bias = cache.get_f32(&graph.inits, &format!("{p}.self_attn.o_proj.bias"))?;

        let norm_conv = cache.get_f32(&graph.inits, &format!("{p}.norm_conv.weight"))?;
        let pw_conv1 = cache.load_q4(&graph.inits, mm_nodes[base + 7])?;
        let pw_conv1_bias = cache.get_f32(&graph.inits, &format!("{p}.conv.pointwise_conv1.bias"))?;
        let dw_conv = cache.load_conv(&graph.inits, conv_nodes[5 + l])?;
        let pw_conv2 = cache.load_q4(&graph.inits, mm_nodes[base + 8])?;
        let pw_conv2_bias = cache.get_f32(&graph.inits, &format!("{p}.conv.pointwise_conv2.bias"))?;

        let norm_ff2 = cache.get_f32(&graph.inits, &format!("{p}.norm_feed_forward2.weight"))?;
        let ff2_gate = cache.load_q4(&graph.inits, mm_nodes[base + 9])?;
        let ff2_gate_bias = cache.get_f32(&graph.inits, &format!("{p}.feed_forward2.gate_proj.bias"))?;
        let ff2_up = cache.load_q4(&graph.inits, mm_nodes[base + 10])?;
        let ff2_up_bias = cache.get_f32(&graph.inits, &format!("{p}.feed_forward2.up_proj.bias"))?;
        let ff2_down = cache.load_q4(&graph.inits, mm_nodes[base + 11])?;
        let ff2_down_bias = cache.get_f32(&graph.inits, &format!("{p}.feed_forward2.down_proj.bias"))?;

        layers.push(EncoderLayerWeights {
            norm_ff1,
            ff1_gate,
            ff1_gate_bias,
            ff1_up,
            ff1_up_bias,
            ff1_down,
            ff1_down_bias,
            norm_self_att,
            q_proj,
            q_norm,
            k_proj,
            k_norm,
            v_proj,
            o_proj,
            o_bias,
            norm_conv,
            pw_conv1,
            pw_conv1_bias,
            dw_conv,
            pw_conv2,
            pw_conv2_bias,
            norm_ff2,
            ff2_gate,
            ff2_gate_bias,
            ff2_up,
            ff2_up_bias,
            ff2_down,
            ff2_down_bias,
        });
    }

    let d_ff = layers[0].ff1_gate.n;
    let enc_head_dim = layers[0].q_norm.len();
    let enc_heads = d_enc / enc_head_dim;
    ensure!(
        enc_heads * enc_head_dim == d_enc,
        "d_enc {d_enc} not divisible by enc_head_dim {enc_head_dim}"
    );
    ensure!(
        inv_freq.len() == enc_head_dim / 2,
        "RoPE inv_freq len {} != {}",
        inv_freq.len(),
        enc_head_dim / 2
    );
    let attn_scale = 1.0f32 / (enc_head_dim as f32).sqrt();
    let conv_kernel = layers[0].dw_conv.dims[2];

    let out_norm = cache.get_f32(&graph.inits, "enc.out_norm.weight")?;
    let proj_node = mm_nodes
        .iter()
        .copied()
        .find(|n| n.name.starts_with("/proj/linear"))
        .context("encoder.onnx missing /proj/linear MatMulNBits")?;
    let proj_linear = cache.load_q4(&graph.inits, proj_node)?;
    let proj_linear_bias = if graph.inits.contains_key("enc.proj.linear.bias") {
        Some(cache.get_f32(&graph.inits, "enc.proj.linear.bias")?)
    } else {
        None
    };

    let cross_k_nodes: Vec<&RawNode> = mm_nodes
        .iter()
        .copied()
        .filter(|n| n.name.starts_with("/k_proj"))
        .collect();
    let cross_v_nodes: Vec<&RawNode> = mm_nodes
        .iter()
        .copied()
        .filter(|n| n.name.starts_with("/v_proj"))
        .collect();
    ensure!(
        !cross_k_nodes.is_empty() && cross_k_nodes.len() == cross_v_nodes.len(),
        "encoder.onnx cross_k ({}) / cross_v ({}) mismatch",
        cross_k_nodes.len(),
        cross_v_nodes.len()
    );

    let mut cross_k_proj = Vec::with_capacity(cross_k_nodes.len());
    let mut cross_k_norm = Vec::with_capacity(cross_k_nodes.len());
    let mut cross_v_proj = Vec::with_capacity(cross_v_nodes.len());
    for i in 0..cross_k_nodes.len() {
        cross_k_proj.push(cache.load_q4(&graph.inits, cross_k_nodes[i])?);
        cross_v_proj.push(cache.load_q4(&graph.inits, cross_v_nodes[i])?);
        let kn = cache.get_f32(
            &graph.inits,
            &format!("dec_layers.{i}.encoder_attn.k_norm.weight"),
        )?;
        cross_k_norm.push(kn);
    }
    let d_dec = cross_k_proj[0].n;
    let dec_head_dim = cross_k_norm[0].len();
    let cross_heads = d_dec / dec_head_dim;

    Ok(EncoderWeights {
        d_enc,
        d_ff,
        enc_heads,
        enc_head_dim,
        attn_scale,
        sub_channels,
        conv_kernel,
        rms_eps,
        inv_freq,
        sub_conv0,
        sub_conv2,
        sub_conv3,
        sub_conv5,
        sub_conv6,
        sub_linear,
        sub_linear_bias,
        layers,
        out_norm,
        proj_linear,
        proj_linear_bias,
        cross_k_proj,
        cross_k_norm,
        cross_v_proj,
        d_dec,
        cross_heads,
        dec_head_dim,
    })
}

/// Parse `decoder.onnx` (+ external `.data`) into structured weights.
pub fn load_decoder_weights(model_dir: &Path) -> Result<DecoderWeights> {
    let path = model_dir.join("decoder.onnx");
    let bytes = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    let graph = parse_onnx_model(&bytes)?;
    let mut cache = ExternalCache::new(model_dir);

    let emb_packed_t = graph
        .inits
        .get("emb_packed")
        .context("decoder.onnx missing emb_packed")?;
    let vocab = emb_packed_t.dims[0];
    let d_dec = emb_packed_t.dims[1] * 2;
    let emb_packed = cache.read_u8(emb_packed_t)?;

    let emb_scales_t = graph
        .inits
        .get("emb_scales")
        .context("decoder.onnx missing emb_scales")?;
    let emb_n_blocks = emb_scales_t.dims[1];
    let emb_block_size = d_dec / emb_n_blocks;
    let emb_scales = cache.read_f32(emb_scales_t)?;

    let emb_zp = cache.get_u8(&graph.inits, "emb_zp")?;
    ensure!(
        emb_zp.len() == vocab * emb_n_blocks,
        "emb_zp len {} != {} * {} (expected 1 byte per block)",
        emb_zp.len(),
        vocab,
        emb_n_blocks
    );

    let cos_t = graph
        .inits
        .get("cos_cache")
        .context("decoder.onnx missing cos_cache")?;
    let head_dim = cos_t.dims[1] * 2;
    let cos_cache = cache.read_f32(cos_t)?;
    let sin_cache = cache.get_f32(&graph.inits, "sin_cache")?;

    let gqa_nodes: Vec<&RawNode> = graph
        .nodes
        .iter()
        .filter(|n| n.op_type == "GroupQueryAttention")
        .collect();
    let mha_nodes: Vec<&RawNode> = graph
        .nodes
        .iter()
        .filter(|n| n.op_type == "MultiHeadAttention")
        .collect();
    let n_layers = gqa_nodes.len();
    ensure!(
        n_layers > 0 && mha_nodes.len() == n_layers,
        "decoder.onnx GQA ({n_layers}) / MHA ({}) mismatch",
        mha_nodes.len()
    );

    let q_heads = usize::try_from(*gqa_nodes[0].attr_ints.get("num_heads").unwrap_or(&8))?;
    let kv_heads = usize::try_from(*gqa_nodes[0].attr_ints.get("kv_num_heads").unwrap_or(&4))?;
    let cross_heads = usize::try_from(*mha_nodes[0].attr_ints.get("num_heads").unwrap_or(&8))?;
    let self_scale = gqa_nodes[0]
        .attr_float
        .get("scale")
        .copied()
        .unwrap_or(1.0 / (head_dim as f32).sqrt());
    let cross_scale = mha_nodes[0]
        .attr_float
        .get("scale")
        .copied()
        .unwrap_or(1.0 / (head_dim as f32).sqrt());

    let rms_eps = graph
        .nodes
        .iter()
        .find(|n| n.op_type == "SkipSimplifiedLayerNormalization")
        .and_then(|n| n.attr_float.get("epsilon").copied())
        .unwrap_or(2.441_406_2e-10);

    let node_by_name: HashMap<&str, &RawNode> = graph
        .nodes
        .iter()
        .map(|n| (n.name.as_str(), n))
        .collect();

    let mut layers = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let find_mm = |suffix: &str| -> Result<&RawNode> {
            let name = format!("l{l}.{suffix}_Q4");
            node_by_name
                .get(name.as_str())
                .copied()
                .with_context(|| format!("decoder.onnx missing node `{name}`"))
        };
        layers.push(DecoderLayerWeights {
            ln1: cache.get_f32(&graph.inits, &format!("l{l}.ln1.weight"))?,
            q: cache.load_q4(&graph.inits, find_mm("q")?)?,
            qn: cache.get_f32(&graph.inits, &format!("l{l}.qn.weight"))?,
            k: cache.load_q4(&graph.inits, find_mm("k")?)?,
            kn: cache.get_f32(&graph.inits, &format!("l{l}.kn.weight"))?,
            v: cache.load_q4(&graph.inits, find_mm("v")?)?,
            o: cache.load_q4(&graph.inits, find_mm("o")?)?,
            ln2: cache.get_f32(&graph.inits, &format!("l{l}.ln2.weight"))?,
            cq: cache.load_q4(&graph.inits, find_mm("cq")?)?,
            cqn: cache.get_f32(&graph.inits, &format!("l{l}.cqn.weight"))?,
            co: cache.load_q4(&graph.inits, find_mm("co")?)?,
            ln3: cache.get_f32(&graph.inits, &format!("l{l}.ln3.weight"))?,
            gate: cache.load_q4(&graph.inits, find_mm("gate")?)?,
            up: cache.load_q4(&graph.inits, find_mm("up")?)?,
            down: cache.load_q4(&graph.inits, find_mm("down")?)?,
        });
    }

    let d_ff = layers[0].gate.n;
    let final_norm = cache.get_f32(&graph.inits, "norm.weight")?;
    let lm_node = node_by_name
        .get("lm_head_Q4")
        .context("decoder.onnx missing lm_head_Q4")?;
    let lm_head = cache.load_q4(&graph.inits, lm_node)?;

    Ok(DecoderWeights {
        vocab,
        d_dec,
        d_ff,
        q_heads,
        kv_heads,
        cross_heads,
        head_dim,
        self_scale,
        cross_scale,
        rms_eps,
        emb_block_size,
        emb_packed,
        emb_scales,
        emb_zp,
        cos_cache,
        sin_cache,
        layers,
        final_norm,
        lm_head,
    })
}

fn extract_const_f32(nodes: &[RawNode], name: &str) -> Result<Vec<f32>> {
    let node = nodes
        .iter()
        .find(|n| n.op_type == "Constant" && n.name == name)
        .with_context(|| format!("missing Constant node `{name}`"))?;
    let t = node
        .attr_tensor
        .get("value")
        .with_context(|| format!("Constant `{name}` missing value tensor"))?;
    if !t.float_data.is_empty() {
        return Ok(t.float_data.clone());
    }
    ensure!(
        t.dtype == TENSOR_FLOAT && t.raw_data.len() % 4 == 0,
        "Constant `{name}` unexpected dtype {} len {}",
        t.dtype,
        t.raw_data.len()
    );
    Ok(t.raw_data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x03ff) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = -14i32;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03ff;
        let exp32 = ((e + 127) as u32) << 23;
        f32::from_bits(sign | exp32 | (f << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (frac << 13))
    } else {
        let exp32 = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits(sign | exp32 | (frac << 13))
    }
}

// ---------------------------------------------------------------------------
// Minimal protobuf wire decoder for ONNX ModelProto
// ---------------------------------------------------------------------------

fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        ensure!(*pos < buf.len(), "truncated varint");
        let b = buf[*pos];
        *pos += 1;
        val |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return Ok(val);
        }
        shift += 7;
        ensure!(shift < 70, "varint too long");
    }
}

fn next_field<'a>(buf: &'a [u8], pos: &mut usize) -> Result<Option<(u64, u64, FieldVal<'a>)>> {
    if *pos >= buf.len() {
        return Ok(None);
    }
    let tag = read_varint(buf, pos)?;
    let field_no = tag >> 3;
    let wire_type = tag & 7;
    let val = match wire_type {
        0 => FieldVal::Varint(read_varint(buf, pos)?),
        1 => {
            ensure!(*pos + 8 <= buf.len(), "truncated fixed64");
            *pos += 8;
            FieldVal::Fixed64
        }
        2 => {
            let len = usize::try_from(read_varint(buf, pos)?)?;
            ensure!(*pos + len <= buf.len(), "truncated bytes field");
            let slice = &buf[*pos..*pos + len];
            *pos += len;
            FieldVal::Bytes(slice)
        }
        5 => {
            ensure!(*pos + 4 <= buf.len(), "truncated fixed32");
            let slice = &buf[*pos..*pos + 4];
            *pos += 4;
            FieldVal::Fixed32(slice)
        }
        other => bail!("unsupported protobuf wire type {other}"),
    };
    Ok(Some((field_no, wire_type, val)))
}

enum FieldVal<'a> {
    Varint(u64),
    Fixed64,
    Bytes(&'a [u8]),
    Fixed32(&'a [u8]),
}

fn parse_onnx_model(buf: &[u8]) -> Result<ParsedGraph> {
    let mut pos = 0;
    while let Some((field_no, _, val)) = next_field(buf, &mut pos)? {
        if field_no == 7 {
            if let FieldVal::Bytes(g) = val {
                return parse_graph(g);
            }
        }
    }
    bail!("ONNX ModelProto missing graph field")
}

fn parse_graph(buf: &[u8]) -> Result<ParsedGraph> {
    let mut nodes = Vec::new();
    let mut inits = BTreeMap::new();
    let mut pos = 0;
    while let Some((field_no, _, val)) = next_field(buf, &mut pos)? {
        if let FieldVal::Bytes(b) = val {
            match field_no {
                1 => nodes.push(parse_node(b)?),
                5 => {
                    let t = parse_tensor(b)?;
                    inits.insert(t.name.clone(), t);
                }
                _ => {}
            }
        }
    }
    Ok(ParsedGraph { nodes, inits })
}

fn parse_node(buf: &[u8]) -> Result<RawNode> {
    let mut node = RawNode::default();
    let mut pos = 0;
    while let Some((field_no, _, val)) = next_field(buf, &mut pos)? {
        if let FieldVal::Bytes(b) = val {
            match field_no {
                1 => node.inputs.push(std::str::from_utf8(b)?.to_owned()),
                2 => node.outputs.push(std::str::from_utf8(b)?.to_owned()),
                3 => node.name = std::str::from_utf8(b)?.to_owned(),
                4 => node.op_type = std::str::from_utf8(b)?.to_owned(),
                5 => {
                    let mut ap = 0;
                    let mut aname = String::new();
                    let mut atype = 0u64;
                    let mut af = 0.0f32;
                    let mut ai = 0i64;
                    let mut atensor: Option<RawTensor> = None;
                    while let Some((afn, _, aval)) = next_field(b, &mut ap)? {
                        match (afn, aval) {
                            (1, FieldVal::Bytes(s)) => aname = std::str::from_utf8(s)?.to_owned(),
                            (2, FieldVal::Fixed32(f)) => {
                                af = f32::from_le_bytes([f[0], f[1], f[2], f[3]]);
                            }
                            (3, FieldVal::Varint(v)) => ai = v as i64,
                            (5, FieldVal::Bytes(tb)) => atensor = Some(parse_tensor(tb)?),
                            (20, FieldVal::Varint(v)) => atype = v,
                            _ => {}
                        }
                    }
                    match atype {
                        ATTR_FLOAT => {
                            node.attr_float.insert(aname, af);
                        }
                        ATTR_INT => {
                            node.attr_ints.insert(aname, ai);
                        }
                        ATTR_TENSOR => {
                            if let Some(t) = atensor {
                                node.attr_tensor.insert(aname, t);
                            }
                        }
                        ATTR_STRING | ATTR_INTS => {}
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }
    Ok(node)
}

fn parse_tensor(buf: &[u8]) -> Result<RawTensor> {
    let mut t = RawTensor::default();
    let mut pos = 0;
    while let Some((field_no, _, val)) = next_field(buf, &mut pos)? {
        match (field_no, val) {
            (1, FieldVal::Varint(v)) => t.dims.push(usize::try_from(v)?),
            (1, FieldVal::Bytes(b)) => {
                let mut p = 0;
                while p < b.len() {
                    t.dims.push(usize::try_from(read_varint(b, &mut p)?)?);
                }
            }
            (2, FieldVal::Varint(v)) => t.dtype = v,
            (4, FieldVal::Fixed32(f)) => {
                t.float_data
                    .push(f32::from_le_bytes([f[0], f[1], f[2], f[3]]));
            }
            (4, FieldVal::Bytes(b)) => {
                for c in b.chunks_exact(4) {
                    t.float_data
                        .push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
            (8, FieldVal::Bytes(b)) => t.name = std::str::from_utf8(b)?.to_owned(),
            (9, FieldVal::Bytes(b)) => t.raw_data = b.to_vec(),
            (13, FieldVal::Bytes(b)) => {
                let mut kp = 0;
                let mut k = String::new();
                let mut v = String::new();
                while let Some((kfn, _, kval)) = next_field(b, &mut kp)? {
                    if let FieldVal::Bytes(s) = kval {
                        match kfn {
                            1 => k = std::str::from_utf8(s)?.to_owned(),
                            2 => v = std::str::from_utf8(s)?.to_owned(),
                            _ => {}
                        }
                    }
                }
                match k.as_str() {
                    "location" => t.ext_location = Some(v),
                    "offset" => t.ext_offset = v.parse()?,
                    "length" => t.ext_length = Some(v.parse()?),
                    _ => {}
                }
            }
            _ => {}
        }
    }
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varint_and_f16_decode() {
        let mut pos = 0;
        let v = read_varint(&[0xac, 0x02], &mut pos).unwrap();
        assert_eq!(v, 300);
        assert_eq!(pos, 2);
        // 1.0 in f16 = 0x3c00, -0.5 = 0xb800
        assert!((f16_to_f32(0x3c00) - 1.0).abs() < 1e-6);
        assert!((f16_to_f32(0xb800) + 0.5).abs() < 1e-6);
    }

    #[test]
    fn q4_dequant_semantics_match_matmulnbits_and_emb() {
        // MatMulNBits: 1 row, 2 blocks of 4 elements each -> q4 = 4 bytes, scales = 2, zp = 1 byte (packed).
        // block 0: q = [1, 2, 3, 4], scale = 0.5, zp = 2 -> [-0.5, 0.0, 0.5, 1.0]
        // block 1: q = [8, 9, 10, 11], scale = 0.25, zp = 8 -> [0.0, 0.25, 0.5, 0.75]
        let q4 = [0x21u8, 0x43, 0x98, 0xba];
        let scales = [0.5f32, 0.25];
        let zp_packed = [0x82u8]; // low=2, high=8
        let mut out_mm = Vec::new();
        for b in 0..2 {
            let z = if b % 2 == 0 {
                zp_packed[b / 2] & 0x0f
            } else {
                zp_packed[b / 2] >> 4
            } as f32;
            let s = scales[b];
            for j in 0..2 {
                let byte = q4[b * 2 + j];
                out_mm.push(((byte & 0x0f) as f32 - z) * s);
                out_mm.push(((byte >> 4) as f32 - z) * s);
            }
        }
        assert_eq!(out_mm, vec![-0.5, 0.0, 0.5, 1.0, 0.0, 0.25, 0.5, 0.75]);

        // Embedding: same q4/scales, except zp is 1 byte per block.
        let emb_zp = [2u8, 8u8];
        let mut out_emb = Vec::new();
        for b in 0..2 {
            let z = emb_zp[b] as f32;
            let s = scales[b];
            for j in 0..2 {
                let byte = q4[b * 2 + j];
                out_emb.push(((byte & 0x0f) as f32 - z) * s);
                out_emb.push(((byte >> 4) as f32 - z) * s);
            }
        }
        assert_eq!(out_mm, out_emb);
    }
}
