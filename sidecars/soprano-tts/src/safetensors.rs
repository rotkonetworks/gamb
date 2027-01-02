//! Zero-dependency `safetensors` binary reader.

use std::collections::HashMap;
use std::path::Path;

use anyhow::ensure;
use anyhow::Context;
use anyhow::Result;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct TensorMeta {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Loaded safetensors archive keeping raw tensor bytes in a single backing buffer.
pub struct SafeTensors {
    data: Vec<u8>,
    data_start: usize,
    meta: HashMap<String, TensorMeta>,
}

impl SafeTensors {
    /// Read and validate a `.safetensors` file from disk.
    pub fn load(path: &Path) -> Result<Self> {
        let data = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        ensure!(data.len() >= 8, "safetensors file too short");
        let hdr_len = usize::try_from(u64::from_le_bytes(data[..8].try_into().unwrap()))
            .context("header length overflow")?;
        let data_start = 8usize
            .checked_add(hdr_len)
            .context("safetensors header offset overflow")?;
        ensure!(data_start <= data.len(), "truncated safetensors header");

        let raw_map: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&data[8..data_start]).context("parse safetensors JSON header")?;
        let payload_len = data.len() - data_start;
        let mut meta = HashMap::with_capacity(raw_map.len());
        for (k, v) in raw_map {
            if k == "__metadata__" {
                continue;
            }
            let m: TensorMeta = serde_json::from_value(v)
                .with_context(|| format!("invalid metadata for tensor `{k}`"))?;
            ensure!(
                m.data_offsets[0] <= m.data_offsets[1] && m.data_offsets[1] <= payload_len,
                "tensor `{k}` offsets out of bounds"
            );
            meta.insert(k, m);
        }
        Ok(Self {
            data,
            data_start,
            meta,
        })
    }

    /// Raw bytes for tensor `name`.
    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let m = self
            .meta
            .get(name)
            .with_context(|| format!("missing tensor `{name}`"))?;
        Ok(&self.data[self.data_start + m.data_offsets[0]..self.data_start + m.data_offsets[1]])
    }

    /// Validate dtype and return raw bytes for a BF16 tensor.
    pub fn bf16_bytes(&self, name: &str) -> Result<&[u8]> {
        let m = self
            .meta
            .get(name)
            .with_context(|| format!("missing BF16 tensor `{name}`"))?;
        ensure!(
            m.dtype == "BF16",
            "tensor `{name}` expected BF16, got {}",
            m.dtype
        );
        self.bytes(name)
    }

    /// Validate dtype and return raw bytes for an F32 tensor.
    pub fn f32_bytes(&self, name: &str) -> Result<&[u8]> {
        let m = self
            .meta
            .get(name)
            .with_context(|| format!("missing F32 tensor `{name}`"))?;
        ensure!(
            m.dtype == "F32",
            "tensor `{name}` expected F32, got {}",
            m.dtype
        );
        self.bytes(name)
    }

    /// Shape slice for tensor `name`.
    #[allow(dead_code)]
    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        let m = self
            .meta
            .get(name)
            .with_context(|| format!("missing tensor `{name}`"))?;
        Ok(&m.shape)
    }
}
