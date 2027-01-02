//! Model manifest validation and throttled SHA-256-verified downloader.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Read;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;

use anyhow::bail;
use anyhow::ensure;
use anyhow::Context;
use anyhow::Result;
use clap::ValueEnum;
use serde::Deserialize;
use sha2::Digest;
use sha2::Sha256;

const MAX_MODEL_FILE_BYTES: u64 = 2_000_000_000;
const REQUIRED_FILES: &[&str] = &[
    "encoder.onnx",
    "encoder.onnx.data",
    "decoder.onnx",
    "decoder.onnx.data",
];

/// Supported Cohere Transcribe ONNX model sizes (matching `sonotxt`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum ModelVariant {
    /// Full Cohere Transcribe 2B (Q4, ~1.37 GB).
    #[default]
    Full,
    /// Nano Cohere Transcribe 450M (Q4, ~293 MB).
    Nano,
}

impl ModelVariant {
    /// Short lowercase identifier for cache dirs and socket names.
    pub fn slug(self) -> &'static str {
        match self {
            Self::Full => "cohere-transcribe-2-onnx-q4",
            Self::Nano => "cohere-transcribe-2-nano-onnx-q4",
        }
    }

    /// HuggingFace base URL ending in `/`.
    pub fn base_url(self) -> &'static str {
        match self {
            Self::Full => "https://huggingface.co/rjwittams/cohere-transcribe-2-onnx-q4/resolve/main/",
            Self::Nano => "https://huggingface.co/rjwittams/cohere-transcribe-2-nano-onnx-q4/resolve/main/",
        }
    }

    /// Local directory holding this model's ONNX files.
    pub fn model_dir(self) -> Result<PathBuf> {
        if let Ok(custom) = std::env::var("GAMB_ASR_MODEL_DIR") {
            let trimmed = custom.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed));
            }
        }
        let base = dirs::data_local_dir().context("cannot resolve XDG data dir for models")?;
        Ok(base.join("gamb").join("models").join(self.slug()))
    }
}

#[derive(Debug, Deserialize)]
struct ManifestEntry {
    sha256: String,
    #[serde(default)]
    size: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct Manifest {
    files: BTreeMap<String, ManifestEntry>,
}

/// Verify that all required ONNX files for `variant` exist locally.
pub fn ensure_present(variant: ModelVariant) -> Result<PathBuf> {
    let dir = variant.model_dir()?;
    for name in REQUIRED_FILES {
        let p = dir.join(name);
        if !p.is_file() {
            bail!(
                "missing model file {} — run `cohere-asr download --model {}` first",
                p.display(),
                match variant {
                    ModelVariant::Full => "full",
                    ModelVariant::Nano => "nano",
                }
            );
        }
    }
    Ok(dir)
}

/// Download and SHA-256 verify all required ONNX files for `variant`.
///
/// Uses single-stream `curl --limit-rate <limit_rate>` so WAN fetches stay
/// safely under the 400 Mbps IPv4 commit.
pub fn download_model(variant: ModelVariant, limit_rate: &str) -> Result<PathBuf> {
    let dir = variant.model_dir()?;
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("create model dir {}", dir.display()))?;

    let manifest_url = format!("{}manifest.json", variant.base_url());
    let manifest_path = dir.join("manifest.json");
    curl_fetch(&manifest_url, &manifest_path, limit_rate, false)?;
    let raw = std::fs::read_to_string(&manifest_path)
        .with_context(|| format!("read {}", manifest_path.display()))?;
    let manifest: Manifest = validate_manifest(&raw)?;

    for name in REQUIRED_FILES {
        let entry = manifest
            .files
            .get(*name)
            .with_context(|| format!("manifest missing required file `{name}`"))?;
        let dest = dir.join(name);
        if dest.is_file() {
            if let Ok(actual) = sha256_file(&dest) {
                if actual == entry.sha256.to_ascii_lowercase() {
                    eprintln!("cohere-asr: already verified {name}");
                    continue;
                }
            }
            eprintln!("cohere-asr: re-downloading {name} (checksum mismatch)");
        }
        let url = format!("{}{name}", variant.base_url());
        let tmp = dir.join(format!("{name}.tmp"));
        eprintln!("cohere-asr: downloading {name} (limit-rate={limit_rate}) ...");
        curl_fetch(&url, &tmp, limit_rate, true)?;
        if let Some(expected_size) = entry.size {
            let actual_size = std::fs::metadata(&tmp)?.len();
            if actual_size != expected_size {
                let _ = std::fs::remove_file(&tmp);
                bail!("{name}: size mismatch (expected {expected_size}, got {actual_size})");
            }
        }
        let actual_sha = sha256_file(&tmp)?;
        let expected_sha = entry.sha256.to_ascii_lowercase();
        if actual_sha != expected_sha {
            let _ = std::fs::remove_file(&tmp);
            bail!("{name}: sha256 mismatch (expected {expected_sha}, got {actual_sha})");
        }
        std::fs::rename(&tmp, &dest)
            .with_context(|| format!("rename {} -> {}", tmp.display(), dest.display()))?;
        eprintln!("cohere-asr: verified {name}");
    }

    Ok(dir)
}

fn curl_fetch(url: &str, dest: &Path, limit_rate: &str, show_progress: bool) -> Result<()> {
    let mut cmd = Command::new("curl");
    cmd.arg("-fL")
        .arg("--limit-rate")
        .arg(limit_rate)
        .arg("-o")
        .arg(dest)
        .arg(url);
    if !show_progress {
        cmd.arg("-sS");
    }
    let status = cmd
        .status()
        .with_context(|| format!("spawn curl for {url}"))?;
    ensure!(status.success(), "curl failed ({status}) for {url}");
    Ok(())
}

fn validate_manifest(raw: &str) -> Result<Manifest> {
    let manifest: Manifest = serde_json::from_str(raw).context("parse model manifest.json")?;
    for (name, entry) in &manifest.files {
        ensure!(
            !name.is_empty()
                && !name.contains("..")
                && name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')),
            "invalid manifest filename `{name}`"
        );
        ensure!(
            entry.sha256.len() == 64 && entry.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
            "invalid sha256 for `{name}`"
        );
        if let Some(size) = entry.size {
            ensure!(size <= MAX_MODEL_FILE_BYTES, "implausible size for `{name}`: {size}");
        }
    }
    Ok(manifest)
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_validation_rejects_path_traversal_and_bad_digest() {
        let bad_name = r#"{"files":{"../evil.onnx":{"sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}}"#;
        assert!(validate_manifest(bad_name).is_err());

        let bad_sha = r#"{"files":{"encoder.onnx":{"sha256":"not-hex"}}}"#;
        assert!(validate_manifest(bad_sha).is_err());

        let ok = r#"{"files":{"encoder.onnx":{"size":10,"sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}}}"#;
        assert!(validate_manifest(ok).is_ok());
    }
}
