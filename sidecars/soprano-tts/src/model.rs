//! Throttled single-stream downloader and path resolver for `Soprano-1.1-80M`.

use std::path::Path;
use std::path::PathBuf;
use std::process::Command;

use anyhow::bail;
use anyhow::ensure;
use anyhow::Context;
use anyhow::Result;

const MODEL_SLUG: &str = "soprano-1.1-80m";
const BASE_URL: &str = "https://huggingface.co/mlx-community/Soprano-1.1-80M-bf16/resolve/main/";

const FILES: &[(&str, u64)] = &[
    ("config.json", 1_249),
    ("tokenizer.json", 1_630_675),
    ("model.safetensors", 280_868_459),
];

/// Local directory holding `Soprano-1.1-80M` files.
pub fn model_dir() -> Result<PathBuf> {
    if let Ok(custom) = std::env::var("GAMB_TTS_MODEL_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    let base = dirs::data_local_dir().context("cannot resolve XDG data dir for TTS models")?;
    Ok(base.join("gamb").join("models").join(MODEL_SLUG))
}

/// Verify all required `Soprano-1.1-80M` files exist locally with expected sizes.
pub fn ensure_present() -> Result<PathBuf> {
    let dir = model_dir()?;
    for (name, expected_size) in FILES {
        let p = dir.join(name);
        if !p.is_file() {
            bail!(
                "missing TTS model file {} — run `soprano-tts download` first",
                p.display()
            );
        }
        let actual_size = std::fs::metadata(&p)?.len();
        ensure!(
            actual_size == *expected_size,
            "TTS model file {} size mismatch (expected {expected_size}, got {actual_size})",
            p.display()
        );
    }
    Ok(dir)
}

/// Download `Soprano-1.1-80M` via single-stream `curl --limit-rate <limit_rate>`.
pub fn download_model(limit_rate: &str) -> Result<PathBuf> {
    let dir = model_dir()?;
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("create model dir {}", dir.display()))?;

    for (name, expected_size) in FILES {
        let dest = dir.join(name);
        if dest.is_file() {
            if let Ok(meta) = std::fs::metadata(&dest) {
                if meta.len() == *expected_size {
                    eprintln!("soprano-tts: already verified {name} ({expected_size} bytes)");
                    continue;
                }
            }
            eprintln!("soprano-tts: re-downloading {name} (size mismatch)");
        }
        let url = format!("{BASE_URL}{name}");
        let tmp = dir.join(format!("{name}.tmp"));
        eprintln!("soprano-tts: downloading {name} (limit-rate={limit_rate}) ...");
        curl_fetch(&url, &tmp, limit_rate, *expected_size > 2_000_000)?;
        let actual_size = std::fs::metadata(&tmp)?.len();
        if actual_size != *expected_size {
            let _ = std::fs::remove_file(&tmp);
            bail!("{name}: size mismatch (expected {expected_size}, got {actual_size})");
        }
        std::fs::rename(&tmp, &dest)
            .with_context(|| format!("rename {} -> {}", tmp.display(), dest.display()))?;
        eprintln!("soprano-tts: verified {name}");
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
