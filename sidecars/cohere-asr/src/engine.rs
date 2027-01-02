//! ONNX Runtime inference engine for Cohere Transcribe 2B / Nano, matching
//! `sonotxt/app/src/lib/asr/cohereWorker.ts`.

use std::path::Path;
use std::path::PathBuf;

use anyhow::anyhow;
use anyhow::bail;
use anyhow::Context;
use anyhow::Result;
use clap::ValueEnum;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::DynValue;
use ort::value::Tensor;
use ort::value::Value;
use ort::value::ValueType;

use crate::features::split_audio;
use crate::features::MelExtractor;
use crate::features::N_MELS;
use crate::guard::guarded_chunk;
use crate::guard::trim_tail;
use crate::guard::ChunkResult;
use crate::guard::STOP_BAR;
use crate::guard::TRIM_BAR;
use crate::tokenizer::Tokenizer;

const DECODER_START: i64 = 13_764; // "▁"
const EOS: i64 = 3;
const MAX_LENGTH: usize = 512;

const MEL_FILTERS_BYTES: &[u8] = include_bytes!("../assets/mel_filters.bin");
const TOKENIZER_JSON: &str = include_str!("../assets/tokenizer.json");

const DEFAULT_ORT_DYLIBS: &[&str] = &[
    "/usr/lib/libonnxruntime.so",
    "/usr/lib/libonnxruntime.so.1",
    "/usr/local/lib/libonnxruntime.so",
];

/// Execution backend selection for Cohere Transcribe inference.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum DeviceChoice {
    /// Prefer native ROCm/HIP GPU when compiled in and available; fall back to CPU ORT.
    #[default]
    Auto,
    /// Require native ROCm/HIP GPU execution.
    Gpu,
    /// Force CPU ONNX Runtime execution.
    Cpu,
}

impl DeviceChoice {
    /// CLI flag string representation.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gpu => "gpu",
            Self::Cpu => "cpu",
        }
    }
}

/// Warm Cohere Transcribe engine backed by native ROCm/HIP GPU or CPU ONNX Runtime.
pub enum AsrEngine {
    #[cfg(cohere_rocm)]
    Rocm(crate::rocm_engine::RocmAsrEngine),
    Cpu(CpuAsrEngine),
}

impl AsrEngine {
    /// Load `encoder.onnx` and `decoder.onnx` from `model_dir` using `device`.
    pub fn load_with_device(model_dir: &Path, device: DeviceChoice) -> Result<Self> {
        match device {
            DeviceChoice::Cpu => Ok(Self::Cpu(CpuAsrEngine::load(model_dir)?)),
            DeviceChoice::Gpu => {
                #[cfg(cohere_rocm)]
                {
                    let eng = crate::rocm_engine::RocmAsrEngine::load(model_dir)?;
                    return Ok(Self::Rocm(eng));
                }
                #[cfg(not(cohere_rocm))]
                {
                    let _ = model_dir;
                    bail!("cohere-asr was built without ROCm/HIP GPU support")
                }
            }
            DeviceChoice::Auto => {
                #[cfg(cohere_rocm)]
                {
                    if crate::rocm_engine::rocm_available() {
                        match crate::rocm_engine::RocmAsrEngine::load(model_dir) {
                            Ok(eng) => return Ok(Self::Rocm(eng)),
                            Err(e) => {
                                eprintln!(
                                    "cohere-asr: ROCm GPU init failed ({e:#}); falling back to CPU"
                                );
                            }
                        }
                    }
                }
                Ok(Self::Cpu(CpuAsrEngine::load(model_dir)?))
            }
        }
    }

    /// Short backend name (`"rocm"` or `"cpu"`).
    pub fn backend_name(&self) -> &'static str {
        match self {
            #[cfg(cohere_rocm)]
            Self::Rocm(_) => "rocm",
            Self::Cpu(_) => "cpu",
        }
    }

    /// Enable or disable per-stage timing logs on `stderr` (ROCm backend).
    pub fn set_profile(&mut self, enabled: bool) {
        #[cfg(cohere_rocm)]
        if let Self::Rocm(eng) = self {
            eng.set_profile(enabled);
        }
        #[cfg(not(cohere_rocm))]
        let _ = enabled;
    }

    /// Transcribe 16 kHz mono audio samples with chunk splitting and loop guards.
    pub fn transcribe(&mut self, samples: &[f32], language: Option<&str>) -> Result<String> {
        match self {
            #[cfg(cohere_rocm)]
            Self::Rocm(eng) => eng.transcribe(samples, language),
            Self::Cpu(eng) => eng.transcribe(samples, language),
        }
    }
}

/// Warm CPU ONNX Runtime session holding encoder, decoder, mel tables, and tokenizer.
pub struct CpuAsrEngine {
    encoder: Session,
    decoder: Session,
    mel: MelExtractor,
    tokenizer: Tokenizer,
    fused_kv: bool,
    kv_heads: usize,
    head_dim: usize,
}

impl CpuAsrEngine {
    /// Load `encoder.onnx` and `decoder.onnx` from `model_dir`.
    pub fn load(model_dir: &Path) -> Result<Self> {
        let dylib = resolve_ort_dylib()?;
        let env = ort::init_from(&dylib)
            .with_context(|| format!("load ONNX Runtime from {}", dylib.display()))?
            .build()
            .map_err(|e| anyhow!("init ort environment: {e}"))?;

        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8);

        let enc_path = model_dir.join("encoder.onnx");
        let dec_path = model_dir.join("decoder.onnx");

        let encoder = Session::builder(&env)
            .map_err(|e| anyhow!("ort encoder builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("ort opt level: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow!("ort threads: {e}"))?
            .commit_from_file(&enc_path)
            .map_err(|e| anyhow!("load {}: {e}", enc_path.display()))?;

        let decoder = Session::builder(&env)
            .map_err(|e| anyhow!("ort decoder builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("ort opt level: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow!("ort threads: {e}"))?
            .commit_from_file(&dec_path)
            .map_err(|e| anyhow!("load {}: {e}", dec_path.display()))?;

        let fused_kv = decoder.inputs().iter().any(|i| i.name() == "past_k_0");
        let kv_name = if fused_kv { "past_k_0" } else { "past_k" };
        let (kv_heads, head_dim) = decoder
            .inputs()
            .iter()
            .find(|i| i.name() == kv_name)
            .and_then(|i| match i.dtype() {
                ValueType::Tensor { shape, .. } if shape.len() >= 4 => {
                    let h = usize::try_from(shape[1]).ok().filter(|&v| v > 0).unwrap_or(4);
                    let d = usize::try_from(shape[3]).ok().filter(|&v| v > 0).unwrap_or(128);
                    Some((h, d))
                }
                _ => None,
            })
            .unwrap_or((4, 128));

        let mel = MelExtractor::from_bytes(MEL_FILTERS_BYTES)?;
        let tokenizer = Tokenizer::from_json(TOKENIZER_JSON)?;

        Ok(Self {
            encoder,
            decoder,
            mel,
            tokenizer,
            fused_kv,
            kv_heads,
            head_dim,
        })
    }

    /// Transcribe 16 kHz mono audio samples with chunk splitting and loop guards.
    pub fn transcribe(&mut self, samples: &[f32], language: Option<&str>) -> Result<String> {
        let chunks = split_audio(samples);
        let mut parts = Vec::with_capacity(chunks.len());
        let mut active_lang = language.map(str::to_owned);

        for chunk in chunks {
            let res = guarded_chunk(
                &mut |audio, lang| self.transcribe_chunk(audio, lang),
                chunk,
                active_lang.as_deref(),
                0,
            )?;
            if active_lang.is_none() {
                active_lang = res.language;
            }
            if !res.text.is_empty() {
                parts.push(res.text);
            }
        }

        let sep = if matches!(active_lang.as_deref(), Some(l) if l.starts_with("zh") || l.starts_with("ja"))
        {
            ""
        } else {
            " "
        };
        Ok(parts.join(sep).replace('\n', " ").trim().to_owned())
    }

    fn build_prompt(&self, language: Option<&str>) -> Result<Vec<i64>> {
        let mut prompt = vec![
            DECODER_START,
            self.tokenizer.id("<|startofcontext|>")?,
            self.tokenizer.id("<|startoftranscript|>")?,
            self.tokenizer.id("<|pnc|>")?,
            self.tokenizer.id("<|verbatim|>")?,
        ];
        if let Some(lang) = language.map(str::trim).filter(|s| !s.is_empty() && *s != "auto") {
            prompt.push(self.tokenizer.id(&format!("<|{lang}|>"))?);
        }
        Ok(prompt)
    }

    fn transcribe_chunk(&mut self, audio: &[f32], language: Option<&str>) -> Result<ChunkResult> {
        let (mel_data, frames) = self.mel.log_mel(audio)?;
        let feats = Tensor::<f32>::from_array((vec![1usize, frames, N_MELS], mel_data))
            .map_err(|e| anyhow!("create features tensor: {e}"))?;

        let enc_inputs = ort::inputs!["features" => feats];
        let mut enc_out = self
            .encoder
            .run(enc_inputs)
            .map_err(|e| anyhow!("encoder run: {e}"))?;

        let cross_k = enc_out
            .remove("cross_k")
            .context("encoder missing `cross_k` output")?;
        let cross_v = enc_out
            .remove("cross_v")
            .context("encoder missing `cross_v` output")?;
        let (layers, cross_k_shape, cross_k_data, cross_v_shape, cross_v_data) = {
            let (ks, kd) = cross_k
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("extract cross_k: {e}"))?;
            let (vs, vd) = cross_v
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("extract cross_v: {e}"))?;
            let l = usize::try_from(ks[0]).context("invalid encoder layers dim")?;
            (
                l,
                ks.iter().map(|&d| d as usize).collect::<Vec<_>>(),
                kd.to_vec(),
                vs.iter().map(|&d| d as usize).collect::<Vec<_>>(),
                vd.to_vec(),
            )
        };
        drop(enc_out);

        let cross_k_val = Tensor::<f32>::from_array((cross_k_shape.clone(), cross_k_data))
            .map_err(|e| anyhow!("repack cross_k: {e}"))?;
        let cross_v_val = Tensor::<f32>::from_array((cross_v_shape.clone(), cross_v_data))
            .map_err(|e| anyhow!("repack cross_v: {e}"))?;

        let prompt = self.build_prompt(language)?;
        let prompt_len = prompt.len();
        let mut cache: Vec<(String, DynValue)> = if self.fused_kv {
            let mut v = Vec::with_capacity(layers * 2);
            for i in 0..layers {
                let k_t = Tensor::<f32>::from_array((vec![1usize, self.kv_heads, 0, self.head_dim], Vec::<f32>::new()))
                    .map_err(|e| anyhow!("empty past_k_{i}: {e}"))?;
                let v_t = Tensor::<f32>::from_array((vec![1usize, self.kv_heads, 0, self.head_dim], Vec::<f32>::new()))
                    .map_err(|e| anyhow!("empty past_v_{i}: {e}"))?;
                v.push((format!("past_k_{i}"), k_t.into_dyn()));
                v.push((format!("past_v_{i}"), v_t.into_dyn()));
            }
            v
        } else {
            let k_t = Tensor::<f32>::from_array((vec![layers, self.kv_heads, 0, self.head_dim], Vec::<f32>::new()))
                .map_err(|e| anyhow!("empty past_k: {e}"))?;
            let v_t = Tensor::<f32>::from_array((vec![layers, self.kv_heads, 0, self.head_dim], Vec::<f32>::new()))
                .map_err(|e| anyhow!("empty past_v: {e}"))?;
            vec![
                ("past_k".to_owned(), k_t.into_dyn()),
                ("past_v".to_owned(), v_t.into_dyn()),
            ]
        };

        let mut ids = prompt;
        let mut past: i32 = 0;
        let mut out_ids: Vec<i64> = Vec::new();
        let mut looped = false;

        while prompt_len + out_ids.len() < MAX_LENGTH {
            let seq_len = ids.len();
            let input_ids = Tensor::<i64>::from_array((vec![1usize, seq_len], ids.clone()))
                .map_err(|e| anyhow!("input_ids tensor: {e}"))?;

            let mut feeds: Vec<(std::borrow::Cow<'_, str>, ort::session::SessionInputValue<'_>)> =
                Vec::with_capacity(cache.len() + 5);
            feeds.push(("input_ids".into(), input_ids.into()));
            feeds.push(("cross_k".into(), (&cross_k_val).into()));
            feeds.push(("cross_v".into(), (&cross_v_val).into()));
            if self.fused_kv {
                let total = past + (seq_len as i32);
                let seqlens_k = Tensor::<i32>::from_array((vec![1usize], vec![total - 1]))
                    .map_err(|e| anyhow!("seqlens_k tensor: {e}"))?;
                let total_seq = Tensor::<i32>::from_array((Vec::<usize>::new(), vec![total]))
                    .map_err(|e| anyhow!("total_seq_len tensor: {e}"))?;
                feeds.push(("seqlens_k".into(), seqlens_k.into()));
                feeds.push(("total_seq_len".into(), total_seq.into()));
            }
            for (name, val) in &cache {
                feeds.push((name.as_str().into(), val.into()));
            }

            let mut res = self
                .decoder
                .run(feeds)
                .map_err(|e| anyhow!("decoder run: {e}"))?;
            past += seq_len as i32;

            let best = {
                let logits = res
                    .get("logits")
                    .context("decoder missing `logits` output")?;
                let (_, data) = logits
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow!("extract logits: {e}"))?;
                let mut best_idx = 0usize;
                let mut best_val = f32::NEG_INFINITY;
                for (i, &val) in data.iter().enumerate() {
                    if val > best_val {
                        best_val = val;
                        best_idx = i;
                    }
                }
                best_idx as i64
            };

            let mut next_cache: Vec<(String, DynValue)> = Vec::with_capacity(cache.len());
            for (name, _) in &cache {
                let present_name = name.replacen("past", "present", 1);
                let val: Value = res
                    .remove(&present_name)
                    .with_context(|| format!("decoder missing `{present_name}` output"))?;
                next_cache.push((name.clone(), val));
            }
            cache = next_cache;

            if best == EOS {
                break;
            }
            out_ids.push(best);
            if out_ids.len() % 8 == 0 && trim_tail(&mut out_ids, STOP_BAR) {
                looped = true;
                break;
            }
            ids = vec![best];
        }

        let capped = !looped && prompt_len + out_ids.len() >= MAX_LENGTH;
        if capped {
            trim_tail(&mut out_ids, TRIM_BAR);
        }

        let (heard, text_ids) = if language.is_some_and(|l| !l.is_empty() && l != "auto") {
            (None, out_ids.as_slice())
        } else {
            self.tokenizer.extract_language(&out_ids)
        };
        let text = self.tokenizer.decode(text_ids).trim().to_owned();
        Ok(ChunkResult {
            text,
            language: language
                .filter(|l| !l.is_empty() && *l != "auto")
                .map(str::to_owned)
                .or(heard),
            capped,
            looped,
        })
    }
}

fn resolve_ort_dylib() -> Result<PathBuf> {
    if let Ok(custom) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(custom.trim());
        if p.is_file() {
            return Ok(p);
        }
        bail!("ORT_DYLIB_PATH does not exist: {}", p.display());
    }
    for candidate in DEFAULT_ORT_DYLIBS {
        let p = Path::new(candidate);
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
    }
    bail!(
        "could not find libonnxruntime.so (set ORT_DYLIB_PATH or install onnxruntime)"
    )
}
