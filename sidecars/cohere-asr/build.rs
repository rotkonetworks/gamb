//! Optional ROCm/HIP kernel build script for `cohere-asr`.
//!
//! When `ROCM_PATH` (default `/opt/rocm`) has `bin/hipcc`, `lib/libamdhip64.so`,
//! and `lib/libhipblas.so`, compiles `kernels/cohere_rocm.hip` into a loadable
//! `.hsaco` code object and enables `cfg(cohere_rocm)`. Otherwise builds
//! cleanly with CPU ORT only.

use std::path::Path;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(cohere_rocm)");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=kernels/cohere_rocm.hip");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=ROCM_ARCH");
    println!("cargo:rerun-if-env-changed=COHERE_ASR_NO_ROCM");

    if std::env::var("COHERE_ASR_NO_ROCM").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    {
        return;
    }

    let rocm = PathBuf::from(std::env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".to_owned()));
    let hipcc = rocm.join("bin/hipcc");
    let lib_dir = rocm.join("lib");
    let kernel_src = Path::new("kernels/cohere_rocm.hip");

    if !hipcc.is_file()
        || !lib_dir.join("libamdhip64.so").exists()
        || !lib_dir.join("libhipblas.so").exists()
        || !kernel_src.is_file()
    {
        return;
    }

    let arch = detect_arch(&rocm);
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR set by cargo"));
    let hsaco = out_dir.join("cohere_rocm.hsaco");

    let status = Command::new(&hipcc)
        .args(["-x", "hip", "-O3", "--genco"])
        .arg(format!("--offload-arch={arch}"))
        .arg("-o")
        .arg(&hsaco)
        .arg(kernel_src)
        .status();

    match status {
        Ok(s) if s.success() && hsaco.is_file() => {
            println!("cargo:rustc-cfg=cohere_rocm");
            println!("cargo:rustc-link-search=native={}", lib_dir.display());
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
            println!("cargo:rustc-link-lib=dylib=amdhip64");
            println!("cargo:rustc-link-lib=dylib=hipblas");
        }
        Ok(s) => {
            println!(
                "cargo:warning=hipcc failed ({s}) for arch={arch}; building cohere-asr without ROCm GPU backend"
            );
        }
        Err(e) => {
            println!(
                "cargo:warning=failed to run hipcc ({e}); building cohere-asr without ROCm GPU backend"
            );
        }
    }
}

fn detect_arch(rocm: &Path) -> String {
    if let Ok(explicit) = std::env::var("ROCM_ARCH") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    let rocminfo = rocm.join("bin/rocminfo");
    if let Ok(output) = Command::new(rocminfo).output() {
        if output.status.success() {
            let text = String::from_utf8_lossy(&output.stdout);
            for line in text.lines() {
                let trimmed = line.trim();
                if let Some(rest) = trimmed.strip_prefix("Name:") {
                    let token = rest.trim();
                    if token.starts_with("gfx")
                        && token.len() >= 6
                        && token[3..].bytes().all(|b| b.is_ascii_hexdigit())
                    {
                        return token.to_owned();
                    }
                }
            }
        }
    }
    "gfx1102".to_owned()
}
