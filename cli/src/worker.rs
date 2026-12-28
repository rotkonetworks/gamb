//! Attested SSH client for ephemeral AMD SEV-SNP confidential workers
//! (`rotko-workerd`).
//!
//! Flow:
//! 1. Generate a fresh 32-byte random challenge nonce and an ephemeral Ed25519
//!    SSH client keypair in a temporary `0700` directory.
//! 2. `POST <url>/attest` with `{ nonce, client_pubkey }`.
//! 3. Verify fail-closed:
//!    - `protocol == "rotko-tee-worker-v1"` and `tee == "amd-sev-snp"`
//!    - exact nonce & client_pubkey echoes, optional `dm-verity` roothash pin
//!    - `REPORT_DATA` (`report[0x50..0x90]`) matches SHA-512 binding of all fields
//!    - `policy.debug == false`, `vmpl == 0`, `sig_algo == 1`
//!    - `expected_measurement` match (`report[0x90..0xC0]`) when provided, OR
//!      `author_key_en == true` with `author_key_digest == ROTKO_AUTHOR_V1`
//!    - ECDSA-P384 hardware signature verified via `openssl` against either:
//!      * AMD KDS `ARK -> ASK -> VCEK` chain pinned to official AMD root SHA-256
//!      * pinned engineering-sample chip `(chip_id, reported_tcb, vcek_sec1)`
//! 4. Write the verified host key to a temporary `known_hosts` file and connect
//!    with `StrictHostKeyChecking=yes`, `UserKnownHostsFile=<tmp>`, and
//!    `IdentitiesOnly=yes`.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, Context as _, Result};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use serde_json::Value;
use sha2::{Digest, Sha256, Sha512};

const DOMAIN_TAG_WORKER: &str = "rotko-tee-worker-v1";
const REPORT_SIZE: usize = 1184;
const REPORT_BODY_LEN: usize = 0x2A0;

const AMD_ARK_SHA256_MILAN: &str =
    "69d063b45344d26a2e94e1f4210de49ef555308287d4c174445c95639a540bcd";
const AMD_ARK_SHA256_GENOA: &str =
    "4c6598d19c18719c5dfd4a7d335f674e5bfe1d8f800cea2cf270c10d103db2f1";
const ROTKO_AUTHOR_V1_DIGEST: &str =
    "84f3b07cc86a1f1fabf3fac9d1c42e4f605f4680cbb9052b2c8c2cc95c5d1aabbc9bb8b2da014ba7f389dfae08f6bafb";

/// ASN.1 DER SubjectPublicKeyInfo prefix for an uncompressed P-384 (secp384r1) point (97 bytes).
const P384_SPKI_PREFIX: &[u8] = &[
    0x30, 0x76, 0x30, 0x10, 0x06, 0x07, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01, 0x06, 0x05,
    0x2b, 0x81, 0x04, 0x00, 0x22, 0x03, 0x62, 0x00,
];

struct PinnedChip {
    label: &'static str,
    chip_id_hex: &'static str,
    reported_tcb: u64,
    vcek_sec1_hex: &'static str,
}

const PINNED_CHIPS: &[PinnedChip] = &[PinnedChip {
    label: "Rotko bkk07, AMD Genoa engineering sample 100-000000894-03",
    chip_id_hex: "8a0c01551d43704314f71d8bcde4060a4a1860c861f03fac28c3606c56753eedc7ae1c845dd53e76cff3db94b430e9de3e8f3de2d80a24456fed6fe2676d2fa6",
    reported_tcb: 0x001c_0000_0000_000c,
    vcek_sec1_hex: "0450731b2154bcf31d8eba918de9906aab01d7b2295b66959182c805adb6e9c554d638acf46165b4f2c8a891acea46a1423c139e6fded6f393f0c823882115e10b490f8073490068cdcf050b36e643be2fc5edff48335ad51d4516d9d29c31b321",
}];

/// Deterministic 64-byte `REPORT_DATA` binding matching `rotko-tee::worker`.
pub fn compute_worker_report_data_hex(
    nonce: &str,
    client_pubkey: &str,
    host_pubkey: &str,
    roothash: &str,
) -> String {
    let mut h = Sha512::new();
    h.update(DOMAIN_TAG_WORKER.as_bytes());
    h.update(b"|");
    h.update(nonce.as_bytes());
    h.update(b"|");
    h.update(client_pubkey.as_bytes());
    h.update(b"|");
    h.update(host_pubkey.as_bytes());
    h.update(b"|");
    h.update(roothash.as_bytes());
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hex_decode(s: &str) -> Result<Vec<u8>> {
    let t = s.trim();
    if t.len() % 2 != 0 {
        bail!("odd-length hex string");
    }
    let mut out = Vec::with_capacity(t.len() / 2);
    let b = t.as_bytes();
    for pair in b.chunks_exact(2) {
        let pair_s = std::str::from_utf8(pair).context("non-utf8 hex")?;
        out.push(u8::from_str_radix(pair_s, 16).context("invalid hex byte")?);
    }
    Ok(out)
}

fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

fn der_encode_integer_be(be_bytes: &[u8]) -> Vec<u8> {
    let mut s = be_bytes;
    while s.len() > 1 && s[0] == 0 {
        s = &s[1..];
    }
    let needs_pad = (s[0] & 0x80) != 0;
    let mut out = Vec::with_capacity(2 + s.len() + usize::from(needs_pad));
    out.push(0x02);
    out.push((s.len() + usize::from(needs_pad)) as u8);
    if needs_pad {
        out.push(0x00);
    }
    out.extend_from_slice(s);
    out
}

/// Convert raw little-endian P-384 `(r[48], s[48])` from an SNP report into ASN.1 DER.
fn encode_ecdsa_p384_der_sig(report: &[u8]) -> Vec<u8> {
    let mut r_be = [0u8; 48];
    let mut s_be = [0u8; 48];
    for i in 0..48 {
        r_be[i] = report[0x2A0 + 47 - i];
        s_be[i] = report[0x2E8 + 47 - i];
    }
    let r_der = der_encode_integer_be(&r_be);
    let s_der = der_encode_integer_be(&s_be);
    let mut seq = Vec::with_capacity(2 + r_der.len() + s_der.len());
    seq.push(0x30);
    seq.push((r_der.len() + s_der.len()) as u8);
    seq.extend_from_slice(&r_der);
    seq.extend_from_slice(&s_der);
    seq
}

fn der_to_pem(label: &str, der: &[u8]) -> String {
    let b64 = B64.encode(der);
    let mut pem = format!("-----BEGIN {label}-----\n");
    for chunk in b64.as_bytes().chunks(64) {
        pem.push_str(std::str::from_utf8(chunk).unwrap_or(""));
        pem.push('\n');
    }
    pem.push_str(&format!("-----END {label}-----\n"));
    pem
}

fn sec1_p384_to_spki_pem(sec1: &[u8]) -> Result<String> {
    if sec1.len() != 97 || sec1[0] != 0x04 {
        bail!("invalid uncompressed P-384 SEC1 public key length");
    }
    let mut spki = Vec::with_capacity(P384_SPKI_PREFIX.len() + sec1.len());
    spki.extend_from_slice(P384_SPKI_PREFIX);
    spki.extend_from_slice(sec1);
    Ok(der_to_pem("PUBLIC KEY", &spki))
}

fn leaf_cert_pem_sha256(pem: &str) -> Result<String> {
    let start = pem
        .find("-----BEGIN CERTIFICATE-----")
        .context("missing BEGIN CERTIFICATE")?;
    let after = &pem[start + "-----BEGIN CERTIFICATE-----".len()..];
    let end = after
        .find("-----END CERTIFICATE-----")
        .context("missing END CERTIFICATE")?;
    let b64: String = after[..end].chars().filter(|c| !c.is_whitespace()).collect();
    let der = B64.decode(b64).context("invalid X.509 certificate base64")?;
    Ok(hex_encode(&Sha256::digest(&der)))
}

fn verify_sig_with_openssl(report: &[u8], pubkey_pem: &str) -> Result<()> {
    let tmp = EphemeralDir::create().context("create temp dir for signature verification")?;
    let pub_p = tmp.path().join("vcek_pub.pem");
    let body_p = tmp.path().join("report_body.bin");
    let sig_p = tmp.path().join("report_sig.der");
    std::fs::write(&pub_p, pubkey_pem.as_bytes())?;
    std::fs::write(&body_p, &report[..REPORT_BODY_LEN])?;
    std::fs::write(&sig_p, encode_ecdsa_p384_der_sig(report))?;

    let out = Command::new("openssl")
        .args(["dgst", "-sha384", "-verify"])
        .arg(&pub_p)
        .arg("-signature")
        .arg(&sig_p)
        .arg(&body_p)
        .output()
        .context("run openssl dgst -sha384 -verify")?;
    if !out.status.success() {
        bail!(
            "AMD SEV-SNP P-384 signature verification FAILED: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(())
}

fn verify_amd_chain_and_sig(report: &[u8], processor: &str, certs: &Value) -> Result<String> {
    let vcek = certs
        .get("vcek")
        .and_then(Value::as_str)
        .context("certs.vcek missing")?;
    let ask = certs
        .get("ask")
        .and_then(Value::as_str)
        .context("certs.ask missing")?;
    let ark = certs
        .get("ark")
        .and_then(Value::as_str)
        .context("certs.ark missing")?;
    if !vcek.contains("BEGIN CERTIFICATE")
        || !ask.contains("BEGIN CERTIFICATE")
        || !ark.contains("BEGIN CERTIFICATE")
    {
        bail!("AMD cert bundle must contain X.509 PEM certificates");
    }

    let ark_fp = leaf_cert_pem_sha256(ark)?;
    match processor {
        "Milan" if ark_fp != AMD_ARK_SHA256_MILAN => {
            bail!("AMD Milan ARK pin mismatch (got {ark_fp})");
        }
        "Genoa" if ark_fp != AMD_ARK_SHA256_GENOA => {
            bail!("AMD Genoa ARK pin mismatch (got {ark_fp})");
        }
        "Milan" | "Genoa" | "Turin" => {}
        other => bail!("unsupported AMD processor family `{other}`"),
    }

    let tmp = EphemeralDir::create().context("create temp dir for AMD cert chain")?;
    let ark_p = tmp.path().join("ark.pem");
    let ask_p = tmp.path().join("ask.pem");
    let vcek_p = tmp.path().join("vcek.pem");
    std::fs::write(&ark_p, ark.as_bytes())?;
    std::fs::write(&ask_p, ask.as_bytes())?;
    std::fs::write(&vcek_p, vcek.as_bytes())?;

    let ver = Command::new("openssl")
        .args(["verify", "-CAfile"])
        .arg(&ark_p)
        .arg("-untrusted")
        .arg(&ask_p)
        .arg(&vcek_p)
        .output()
        .context("run openssl verify")?;
    if !ver.status.success() {
        bail!(
            "AMD cert chain verification FAILED: {}",
            String::from_utf8_lossy(&ver.stderr).trim()
        );
    }

    let pub_out = Command::new("openssl")
        .args(["x509", "-in"])
        .arg(&vcek_p)
        .args(["-pubkey", "-noout"])
        .output()
        .context("extract VCEK public key")?;
    if !pub_out.status.success() {
        bail!("failed to extract VCEK public key");
    }
    let pub_pem = String::from_utf8(pub_out.stdout).context("invalid VCEK pubkey UTF-8")?;
    verify_sig_with_openssl(report, &pub_pem)?;
    Ok("amd-kds-vcek".to_owned())
}

fn verify_pinned_chip_sig(report: &[u8]) -> Result<String> {
    let chip_id = hex_encode(&report[0x1A0..0x1E0]);
    let reported_tcb = read_u64_le(report, 0x180);
    let pin = PINNED_CHIPS
        .iter()
        .find(|p| p.chip_id_hex.eq_ignore_ascii_case(&chip_id) && p.reported_tcb == reported_tcb)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "refusing worker: chip {}… at TCB {:016x} has no AMD KDS certs and is not pinned",
                &chip_id[..16],
                reported_tcb
            )
        })?;
    let sec1 = hex_decode(pin.vcek_sec1_hex)?;
    let pub_pem = sec1_p384_to_spki_pem(&sec1)?;
    verify_sig_with_openssl(report, &pub_pem)?;
    Ok(format!("pinned:{}", pin.label))
}

/// Extract host string from an `http(s)://host[:port]` URL.
pub fn extract_url_host(url: &str) -> Result<String> {
    let trimmed = url.trim();
    let rest = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .unwrap_or(trimmed);
    let authority = rest.split(&['/', '?', '#'][..]).next().unwrap_or("");
    let host = if let Some(after) = authority.strip_prefix('[') {
        let end = after.find(']').context("invalid IPv6 host")?;
        &after[..end]
    } else if let Some((h, _p)) = authority.split_once(':') {
        h
    } else {
        authority
    };
    if host.is_empty() || host.starts_with('-') || host.chars().any(char::is_whitespace) {
        bail!("invalid worker host in URL `{url}`");
    }
    Ok(host.to_owned())
}

/// Verify the worker's attestation response bindings, hardware policy, release
/// identity, and AMD SEV-SNP ECDSA-P384 signature fail-closed.
#[allow(dead_code)]
pub fn verify_response_bindings(
    att: &Value,
    expected_nonce: &str,
    expected_client_pubkey: &str,
    expected_roothash: Option<&str>,
) -> Result<VerifiedBindings> {
    verify_response_bindings_with_measurement(
        att,
        expected_nonce,
        expected_client_pubkey,
        expected_roothash,
        None,
    )
}

pub fn verify_response_bindings_with_measurement(
    att: &Value,
    expected_nonce: &str,
    expected_client_pubkey: &str,
    expected_roothash: Option<&str>,
    expected_measurement: Option<&str>,
) -> Result<VerifiedBindings> {
    let proto = att.get("protocol").and_then(Value::as_str).unwrap_or("");
    if proto != DOMAIN_TAG_WORKER {
        bail!("unexpected worker protocol `{proto}` (expected `{DOMAIN_TAG_WORKER}`)");
    }
    let tee = att.get("tee").and_then(Value::as_str).unwrap_or("");
    if tee != "amd-sev-snp" {
        bail!("refusing worker: expected tee=\"amd-sev-snp\", got `{tee}`");
    }
    let nonce = att.get("nonce").and_then(Value::as_str).unwrap_or("");
    if nonce != expected_nonce {
        bail!("worker attestation nonce mismatch");
    }
    let client_pub = att
        .get("client_pubkey")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if client_pub != expected_client_pubkey.trim() {
        bail!("worker attestation client_pubkey mismatch");
    }
    let host_pub = att
        .get("host_pubkey")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_owned();
    if !host_pub.starts_with("ssh-ed25519 ") || host_pub.contains('\n') || host_pub.contains('\r') {
        bail!("worker returned invalid host_pubkey");
    }
    let roothash = att
        .get("dm_verity")
        .and_then(|d| d.get("roothash"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if let Some(want) = expected_roothash {
        let want_norm = want.trim().to_ascii_lowercase();
        if !want_norm.is_empty() && roothash != want_norm {
            bail!("dm-verity roothash mismatch (expected {want_norm}, got {roothash})");
        }
    }

    let want_rd_hex =
        compute_worker_report_data_hex(expected_nonce, client_pub, &host_pub, &roothash);
    let got_rd_hex = att
        .get("report_data_hex")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if got_rd_hex != want_rd_hex {
        bail!("worker report_data_hex does not match expected binding");
    }

    let report_hex = att
        .get("report_hex")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let report = hex_decode(report_hex).context("invalid report_hex")?;
    if report.len() != REPORT_SIZE {
        bail!("invalid SNP report length: expected {REPORT_SIZE}, got {}", report.len());
    }

    // Verify hardware report_data binding.
    let actual_rd_hex = hex_encode(&report[0x50..0x90]);
    if actual_rd_hex != want_rd_hex {
        bail!("hardware report bytes [0x50..0x90] do not match expected binding");
    }

    // Hardware security policy checks.
    let policy = read_u64_le(&report, 0x08);
    if (policy & (1 << 19)) != 0 {
        bail!("UNTRUSTED: SEV-SNP debug_allowed=true (host can inspect RAM!)");
    }
    let vmpl = read_u32_le(&report, 0x30);
    if vmpl != 0 {
        bail!("unexpected VMPL={vmpl} (expected 0)");
    }
    let sig_algo = read_u32_le(&report, 0x34);
    if sig_algo != 1 {
        bail!("unsupported SNP signature algo {sig_algo} (expected 1 = ECDSA P-384)");
    }

    // Verify launch measurement or Rotko release author key digest.
    let measurement_hex = hex_encode(&report[0x90..0xC0]);
    let author_key_en = (report[0x48] & 1) == 1;
    let author_key_digest_hex = hex_encode(&report[0x110..0x140]);
    if let Some(want_meas) = expected_measurement.map(str::trim).filter(|s| !s.is_empty()) {
        if !measurement_hex.eq_ignore_ascii_case(want_meas) {
            bail!("SNP measurement mismatch (expected {want_meas}, got {measurement_hex})");
        }
    } else if !author_key_en || !author_key_digest_hex.eq_ignore_ascii_case(ROTKO_AUTHOR_V1_DIGEST) {
        bail!(
            "refusing worker: report is not signed by Rotko release author key (author_key_en={author_key_en})"
        );
    }

    let processor = att
        .get("processor")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_owned();

    // Verify ECDSA-P384 hardware signature against AMD KDS chain or pinned chip.
    let trust_source = if let Some(certs) = att.get("certs").filter(|v| !v.is_null()) {
        verify_amd_chain_and_sig(&report, &processor, certs)?
    } else {
        verify_pinned_chip_sig(&report)?
    };

    let ssh_user = att
        .get("ssh_user")
        .and_then(Value::as_str)
        .unwrap_or("worker")
        .to_owned();
    let ssh_port = att
        .get("ssh_port")
        .and_then(Value::as_u64)
        .map(|p| p as u16)
        .unwrap_or(2222);
    let host_fp = att
        .get("host_key_fingerprint")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_owned();

    Ok(VerifiedBindings {
        host_pubkey: host_pub,
        host_key_fingerprint: host_fp,
        ssh_user,
        ssh_port,
        roothash,
        processor,
        trust_source,
    })
}

#[derive(Debug, Clone)]
pub struct VerifiedBindings {
    pub host_pubkey: String,
    pub host_key_fingerprint: String,
    pub ssh_user: String,
    pub ssh_port: u16,
    pub roothash: String,
    pub processor: String,
    pub trust_source: String,
}

fn random_nonce_hex() -> Result<String> {
    let mut bytes = [0u8; 32];
    let mut f = std::fs::File::open("/dev/urandom").context("open /dev/urandom")?;
    use std::io::Read as _;
    f.read_exact(&mut bytes).context("read /dev/urandom")?;
    Ok(hex_encode(&bytes))
}

fn canonical_ed25519_pub(raw: &str) -> Result<String> {
    let mut parts = raw.trim().split_whitespace();
    let kind = parts.next().context("missing SSH key type")?;
    let blob = parts.next().context("missing SSH key blob")?;
    if kind != "ssh-ed25519" {
        bail!("expected ssh-ed25519 key, got `{kind}`");
    }
    Ok(format!("{kind} {blob}"))
}

fn write_known_hosts(path: &Path, host: &str, port: u16, host_pubkey: &str) -> Result<()> {
    let entry = if port == 22 {
        format!("{host} {host_pubkey}\n")
    } else {
        format!("[{host}]:{port} {host_pubkey}\n")
    };
    std::fs::write(path, entry.as_bytes()).context("write temporary known_hosts")?;
    let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    Ok(())
}

/// Zero-dependency RAII temporary directory (`0700`) that zeroes regular files before removal.
struct EphemeralDir(PathBuf);

impl EphemeralDir {
    fn create() -> std::io::Result<Self> {
        let mut rnd = [0u8; 16];
        {
            use std::io::Read as _;
            let mut f = std::fs::File::open("/dev/urandom")?;
            f.read_exact(&mut rnd)?;
        }
        let dir = std::env::temp_dir().join(format!(
            "gamb-worker-{}-{}",
            std::process::id(),
            hex_encode(&rnd)
        ));
        std::fs::create_dir_all(&dir)?;
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for EphemeralDir {
    fn drop(&mut self) {
        if let Ok(entries) = std::fs::read_dir(&self.0) {
            for entry in entries.flatten() {
                let p = entry.path();
                if let Ok(meta) = std::fs::metadata(&p) {
                    if meta.is_file() && meta.len() <= 1024 * 1024 {
                        let zeros = vec![0u8; meta.len() as usize];
                        let _ = std::fs::write(&p, zeros);
                    }
                }
            }
        }
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Attest an ephemeral confidential worker and launch a pinned single-session SSH connection.
pub async fn connect(url: &str, roothash: Option<&str>, exec: Option<&str>) -> Result<()> {
    connect_with_measurement(url, roothash, None, exec).await
}

pub async fn connect_with_measurement(
    url: &str,
    roothash: Option<&str>,
    expected_measurement: Option<&str>,
    exec: Option<&str>,
) -> Result<()> {
    let origin = url.trim().trim_end_matches('/');
    let full_url = if origin.contains("://") {
        origin.to_owned()
    } else {
        format!("https://{origin}")
    };
    let host = extract_url_host(&full_url)?;

    let tmp = EphemeralDir::create().context("create ephemeral SSH directory")?;
    let key_path = tmp.path().join("id_ed25519");
    let pub_path = tmp.path().join("id_ed25519.pub");
    let kh_path = tmp.path().join("known_hosts");

    let keygen = Command::new("ssh-keygen")
        .args(["-q", "-t", "ed25519", "-N", "", "-C", "gamb-worker", "-f"])
        .arg(&key_path)
        .status()
        .context("run ssh-keygen for ephemeral worker key")?;
    if !keygen.success() {
        bail!("ssh-keygen exited with {keygen}");
    }
    let client_pubkey = canonical_ed25519_pub(
        &std::fs::read_to_string(&pub_path).context("read ephemeral SSH public key")?,
    )?;
    let nonce = random_nonce_hex()?;

    let attest_url = format!("{full_url}/attest");
    eprintln!("Attesting confidential worker at {attest_url} ...");
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(20))
        .build()
        .context("build HTTP client")?;
    let resp = client
        .post(&attest_url)
        .header("content-type", "application/json")
        .body(
            serde_json::json!({
                "nonce": nonce,
                "client_pubkey": client_pubkey,
            })
            .to_string(),
        )
        .send()
        .await
        .with_context(|| format!("POST {attest_url}"))?;
    let status = resp.status();
    let text = resp.text().await.context("read attestation response")?;
    if !status.is_success() {
        bail!("worker attestation failed (HTTP {status}): {text}");
    }
    let att: Value = serde_json::from_str(&text).context("parse attestation JSON")?;
    let verified = verify_response_bindings_with_measurement(
        &att,
        &nonce,
        &client_pubkey,
        roothash,
        expected_measurement,
    )?;

    eprintln!("Worker attested (AMD SEV-SNP, {}):", verified.trust_source);
    eprintln!("  processor  {}", verified.processor);
    eprintln!(
        "  dm-verity  {}",
        if verified.roothash.is_empty() { "none" } else { &verified.roothash }
    );
    eprintln!("  host key   {}", verified.host_key_fingerprint);
    eprintln!("  ssh        {}@{}:{}", verified.ssh_user, host, verified.ssh_port);

    write_known_hosts(&kh_path, &host, verified.ssh_port, &verified.host_pubkey)?;

    let mut ssh = Command::new("ssh");
    ssh.args([
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        &format!("UserKnownHostsFile={}", kh_path.display()),
        "-o",
        "ConnectTimeout=15",
        "-i",
    ])
    .arg(&key_path)
    .arg("-p")
    .arg(verified.ssh_port.to_string())
    .arg(format!("{}@{host}", verified.ssh_user));
    if let Some(cmd) = exec {
        ssh.arg("--").arg(cmd);
    }
    let exit = ssh.status().context("launch pinned ssh session")?;
    if !exit.success() {
        bail!("worker ssh exited with {exit}");
    }
    Ok(())
}

const WORKER_MANIFEST_URL: &str = "https://rotko.net/tee-releases/worker-measured-latest.json";

async fn resolve_worker_manifest(
    client: &reqwest::Client,
    explicit_rh: Option<&str>,
    vcpu: u32,
) -> Result<(String, Option<String>)> {
    if let Some(rh) = explicit_rh.map(str::trim).filter(|s| !s.is_empty()) {
        if rh.len() != 64 || !rh.bytes().all(|b| b.is_ascii_hexdigit()) {
            bail!("--roothash must be 64 hex characters");
        }
        return Ok((rh.to_ascii_lowercase(), None));
    }
    let resp = client
        .get(WORKER_MANIFEST_URL)
        .send()
        .await
        .with_context(|| format!("fetch {WORKER_MANIFEST_URL}"))?;
    if !resp.status().is_success() {
        bail!(
            "failed to fetch worker manifest ({}): HTTP {}",
            WORKER_MANIFEST_URL,
            resp.status()
        );
    }
    let v: Value = resp.json().await.context("parse worker manifest JSON")?;
    let rh = v
        .pointer("/bundle/dm_verity_roothash")
        .and_then(|x| x.as_str())
        .map(str::trim)
        .unwrap_or("");
    if rh.len() != 64 || !rh.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("worker manifest missing valid 64-hex dm_verity_roothash");
    }
    let meas = v
        .pointer("/bundle/launches")
        .and_then(Value::as_array)
        .and_then(|arr| {
            arr.iter()
                .find(|e| e.get("vcpu").and_then(Value::as_u64) == Some(vcpu as u64))
        })
        .and_then(|e| e.get("measurement"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| s.len() == 96 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(str::to_ascii_lowercase);
    Ok((rh.to_ascii_lowercase(), meas))
}

/// Spawn a new ephemeral AMD SEV-SNP confidential worker via `POST /v1/workers`,
/// wait for `/healthz`, verify its signed `dm-verity` root hash, and connect.
pub async fn spawn(
    api: &str,
    token: Option<&str>,
    vcpu: u32,
    ram_gb: u32,
    roothash: Option<&str>,
    exec: Option<&str>,
) -> Result<()> {
    if !matches!(vcpu, 1 | 2 | 4 | 8) {
        bail!("unsupported confidential worker vCPU count: {vcpu} (expected 1, 2, 4, or 8)");
    }
    let env_tok = std::env::var("ROTKO_API_TOKEN").ok();
    let tok = token
        .or(env_tok.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "missing API token: pass --token or set ROTKO_API_TOKEN \
                 (or pay anonymously via HTTP 402: POST https://api.rotko.net/v1/mpp/deploy with {{\"preset\":\"tee-worker\"}})"
            )
        })?;

    let api_base = api.trim().trim_end_matches('/');
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(40))
        .build()
        .context("build HTTP client")?;

    let (pinned_roothash, pinned_meas) = resolve_worker_manifest(&client, roothash, vcpu).await?;
    eprintln!("Spawning ephemeral confidential worker ({vcpu} vCPU, {ram_gb} GiB RAM) ...");

    let create_url = format!("{api_base}/v1/workers");
    let resp = client
        .post(&create_url)
        .bearer_auth(tok)
        .json(&serde_json::json!({
            "vcpu": vcpu,
            "ram_gb": ram_gb,
            "ipv4": true,
        }))
        .send()
        .await
        .with_context(|| format!("POST {create_url}"))?;
    let status = resp.status();
    let body_text = resp.text().await.context("read POST /v1/workers response")?;
    if !status.is_success() {
        bail!("worker spawn failed (HTTP {status}): {body_text}");
    }
    let mut info: Value = serde_json::from_str(&body_text).context("parse worker spawn JSON")?;
    let worker_id = info
        .get("id")
        .and_then(|v| v.as_str())
        .map(str::to_owned)
        .unwrap_or_default();

    let poll_deadline = std::time::Instant::now() + std::time::Duration::from_secs(90);
    while info.get("status").and_then(|v| v.as_str()) != Some("active")
        || info.get("worker_url").and_then(|v| v.as_str()).is_none()
    {
        if info.get("status").and_then(|v| v.as_str()) == Some("failed") {
            bail!("confidential worker provisioning failed: {info}");
        }
        if std::time::Instant::now() >= poll_deadline {
            bail!("timed out waiting for confidential worker to become active: {info}");
        }
        if worker_id.is_empty() {
            bail!("spawn response missing worker id: {info}");
        }
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        let poll_url = format!("{api_base}/v1/workers/{worker_id}");
        if let Ok(r) = client.get(&poll_url).bearer_auth(tok).send().await {
            if r.status().is_success() {
                if let Ok(v) = r.json::<Value>().await {
                    info = v;
                }
            }
        }
    }

    let worker_url = info
        .get("worker_url")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow::anyhow!("worker active but missing worker_url: {info}"))?
        .to_owned();
    eprintln!("Worker {worker_id} provisioned at {worker_url}; waiting for /healthz ...");

    let health_url = format!("{}/healthz", worker_url.trim_end_matches('/'));
    let health_deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let mut ready = false;
    while std::time::Instant::now() < health_deadline {
        if let Ok(r) = client.get(&health_url).send().await {
            if r.status().is_success() {
                ready = true;
                break;
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
    }
    if !ready {
        bail!("timed out waiting for {health_url}");
    }

    connect_with_measurement(&worker_url, Some(&pinned_roothash), pinned_meas.as_deref(), exec).await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_att(nonce: &str, client: &str, host: &str, rh: &str) -> Value {
        let rd = compute_worker_report_data_hex(nonce, client, host, rh);
        let mut report = vec![0u8; REPORT_SIZE];
        report[0x34..0x38].copy_from_slice(&1u32.to_le_bytes()); // sig_algo = ECDSA P-384
        report[0x48] = 1; // author_key_en
        let author = hex_decode(ROTKO_AUTHOR_V1_DIGEST).unwrap();
        report[0x110..0x140].copy_from_slice(&author);
        let rd_bytes = hex_decode(&rd).unwrap();
        report[0x50..0x90].copy_from_slice(&rd_bytes);
        serde_json::json!({
            "protocol": DOMAIN_TAG_WORKER,
            "tee": "amd-sev-snp",
            "processor": "Genoa",
            "nonce": nonce,
            "client_pubkey": client,
            "host_pubkey": host,
            "host_key_fingerprint": "SHA256:test",
            "ssh_user": "worker",
            "ssh_port": 2222,
            "dm_verity": { "roothash": rh },
            "report_data_hex": rd,
            "report_hex": hex_encode(&report),
        })
    }

    #[test]
    fn rejects_unsigned_debug_vmpl_and_tampered_reports() {
        let nonce = "0123456789abcdef0123456789abcdef";
        let client = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIclienttest";
        let host = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIhosttest";
        let rh = "a".repeat(64);
        let att = sample_att(nonce, client, host, &rh);

        // Unsigned zero-sig report MUST fail closed!
        let err = verify_response_bindings(&att, nonce, client, Some(&rh)).unwrap_err();
        assert!(format!("{err:#}").contains("not pinned"), "got: {err:#}");

        assert!(verify_response_bindings(&att, "bad-nonce", client, Some(&rh)).is_err());
        assert!(verify_response_bindings(&att, nonce, host, Some(&rh)).is_err());
        assert!(verify_response_bindings(&att, nonce, client, Some(&"b".repeat(64))).is_err());

        // debug_allowed=true must be rejected before signature check
        let mut dbg = att.clone();
        let mut rep = hex_decode(dbg["report_hex"].as_str().unwrap()).unwrap();
        rep[0x08..0x10].copy_from_slice(&(1u64 << 19).to_le_bytes());
        dbg["report_hex"] = Value::String(hex_encode(&rep));
        let err = verify_response_bindings(&dbg, nonce, client, Some(&rh)).unwrap_err();
        assert!(format!("{err:#}").contains("debug_allowed"), "got: {err:#}");

        // VMPL != 0 must be rejected
        let mut vmpl = att.clone();
        let mut rep = hex_decode(vmpl["report_hex"].as_str().unwrap()).unwrap();
        rep[0x30..0x34].copy_from_slice(&1u32.to_le_bytes());
        vmpl["report_hex"] = Value::String(hex_encode(&rep));
        let err = verify_response_bindings(&vmpl, nonce, client, Some(&rh)).unwrap_err();
        assert!(format!("{err:#}").contains("VMPL"), "got: {err:#}");
    }

    #[test]
    fn openssl_p384_der_roundtrip_verifies_valid_signature() {
        // Generate an ephemeral P-384 keypair, sign a synthetic 0x2A0 body,
        // pack (r, s) as SNP little-endian 72-byte slots, and verify!
        let tmp = EphemeralDir::create().unwrap();
        let priv_p = tmp.path().join("k.pem");
        let pub_p = tmp.path().join("p.pem");
        let body_p = tmp.path().join("body.bin");
        let sig_p = tmp.path().join("sig.der");
        assert!(Command::new("openssl")
            .args(["ecparam", "-name", "secp384r1", "-genkey", "-noout", "-out"])
            .arg(&priv_p)
            .status()
            .unwrap()
            .success());
        assert!(Command::new("openssl")
            .args(["ec", "-in"])
            .arg(&priv_p)
            .args(["-pubout", "-out"])
            .arg(&pub_p)
            .status()
            .unwrap()
            .success());
        let mut report = vec![0u8; REPORT_SIZE];
        report[0..8].copy_from_slice(b"rotkotee");
        std::fs::write(&body_p, &report[..REPORT_BODY_LEN]).unwrap();
        assert!(Command::new("openssl")
            .args(["dgst", "-sha384", "-sign"])
            .arg(&priv_p)
            .arg("-out")
            .arg(&sig_p)
            .arg(&body_p)
            .status()
            .unwrap()
            .success());

        // Parse DER SEQUENCE { INTEGER r, INTEGER s } -> LE 48-byte slots at 0x2A0/0x2E8
        let der = std::fs::read(&sig_p).unwrap();
        assert_eq!(der[0], 0x30);
        let mut off = 2usize;
        assert_eq!(der[off], 0x02);
        let rlen = der[off + 1] as usize;
        let r_bytes = &der[off + 2..off + 2 + rlen];
        off = off + 2 + rlen;
        assert_eq!(der[off], 0x02);
        let slen = der[off + 1] as usize;
        let s_bytes = &der[off + 2..off + 2 + slen];

        let mut r_be = [0u8; 48];
        let r_trim = if r_bytes.len() > 48 { &r_bytes[r_bytes.len() - 48..] } else { r_bytes };
        r_be[48 - r_trim.len()..].copy_from_slice(r_trim);
        let mut s_be = [0u8; 48];
        let s_trim = if s_bytes.len() > 48 { &s_bytes[s_bytes.len() - 48..] } else { s_bytes };
        s_be[48 - s_trim.len()..].copy_from_slice(s_trim);

        for i in 0..48 {
            report[0x2A0 + 47 - i] = r_be[i];
            report[0x2E8 + 47 - i] = s_be[i];
        }

        let pub_pem = std::fs::read_to_string(&pub_p).unwrap();
        verify_sig_with_openssl(&report, &pub_pem).expect("valid signature verifies");

        report[0] ^= 1;
        assert!(verify_sig_with_openssl(&report, &pub_pem).is_err());
    }

    #[test]
    fn extracts_worker_host_safely() {
        assert_eq!(
            extract_url_host("https://w1.tee.rotko.net:8444/attest").unwrap(),
            "w1.tee.rotko.net"
        );
        assert_eq!(extract_url_host("http://127.0.0.1:8444").unwrap(), "127.0.0.1");
        assert!(extract_url_host("https://-oProxyCommand=id").is_err());
    }
}
