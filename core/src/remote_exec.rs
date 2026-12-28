//! Phase 4 remote SSH / container `zish` execution argv builders.
//!
//! Produces pure argv vectors with fail-closed defaults (`BatchMode=yes`,
//! `StrictHostKeyChecking=yes`). Never builds an interpolated local shell string.

use serde::{Deserialize, Serialize};

/// Supported container CLIs for remote `zish` execution.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ContainerRuntime {
    Podman,
    Docker,
}

impl ContainerRuntime {
    pub const fn binary(self) -> &'static str {
        match self {
            Self::Podman => "podman",
            Self::Docker => "docker",
        }
    }
}

/// Target transport for executing `zish -c <cmd>` remotely.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RemoteTarget {
    Ssh {
        host: String,
        #[serde(default)]
        user: Option<String>,
        #[serde(default)]
        port: Option<u16>,
        #[serde(default)]
        identity_file: Option<String>,
        #[serde(default)]
        known_hosts_file: Option<String>,
        #[serde(default = "default_zish")]
        zish_bin: String,
    },
    Container {
        runtime: ContainerRuntime,
        name: String,
        #[serde(default)]
        workdir: Option<String>,
        #[serde(default = "default_zish")]
        zish_bin: String,
    },
    QuicHand {
        peer_id: String,
        addr: String,
        #[serde(default = "default_quicnet")]
        quic_bin: String,
        #[serde(default = "default_zish")]
        zish_bin: String,
    },
}

fn default_zish() -> String {
    "zish".to_owned()
}

fn default_quicnet() -> String {
    "quicnet".to_owned()
}

/// Result of automatic local-vs-remote command placement (Nanocode Hands style).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlacementDecision {
    Local { reason: &'static str },
    RemoteHand { hand: String, reason: &'static str },
}

/// Decide whether `command` runs locally or escalates to a remote GPU/build Hand.
pub fn decide_placement(
    command: &str,
    gpu_hand: Option<&str>,
    build_hand: Option<&str>,
) -> PlacementDecision {
    let lower = command.to_ascii_lowercase();
    const GPU_MARKERS: &[&str] = &[
        "rocminfo", "hipcc", "rocm-smi", "amd-smi", "podman", "docker", "exl3", "glimmer",
    ];
    if let Some(hand) = gpu_hand.filter(|h| !h.trim().is_empty()) {
        if GPU_MARKERS.iter().any(|m| lower.contains(m)) {
            return PlacementDecision::RemoteHand {
                hand: hand.to_owned(),
                reason: "gpu/rocm/container command",
            };
        }
    }
    const BUILD_MARKERS: &[&str] = &[
        "cargo build",
        "cargo test",
        "cargo check",
        "make ",
        "zig build",
        "cmake",
        "ninja",
    ];
    if let Some(hand) = build_hand.filter(|h| !h.trim().is_empty()) {
        if BUILD_MARKERS.iter().any(|m| lower.contains(m)) {
            return PlacementDecision::RemoteHand {
                hand: hand.to_owned(),
                reason: "heavy native build command",
            };
        }
    }
    PlacementDecision::Local {
        reason: "fast local operation",
    }
}

/// Build a safe `(program, args)` tuple to execute `command` under remote `zish`.
pub fn build_zish_argv(target: &RemoteTarget, command: &str) -> Result<(String, Vec<String>), String> {
    if command.contains('\0') {
        return Err("command contains NUL byte".into());
    }
    match target {
        RemoteTarget::Ssh {
            host,
            user,
            port,
            identity_file,
            known_hosts_file,
            zish_bin,
        } => {
            if host.trim().is_empty() || host.starts_with('-') || host.chars().any(char::is_whitespace) {
                return Err("invalid ssh host".into());
            }
            if zish_bin.trim().is_empty() || zish_bin.chars().any(char::is_whitespace) {
                return Err("invalid remote zish binary".into());
            }
            let mut args = vec![
                "-o".to_owned(),
                "BatchMode=yes".to_owned(),
                "-o".to_owned(),
                "StrictHostKeyChecking=yes".to_owned(),
            ];
            if let Some(ref kh) = known_hosts_file {
                if kh.trim().is_empty() || kh.starts_with('-') {
                    return Err("invalid known_hosts file".into());
                }
                args.push("-o".to_owned());
                args.push(format!("UserKnownHostsFile={kh}"));
                args.push("-o".to_owned());
                args.push("IdentitiesOnly=yes".to_owned());
            }
            if let Some(p) = port {
                args.push("-p".to_owned());
                args.push(p.to_string());
            }
            if let Some(ref key) = identity_file {
                if key.trim().is_empty() || key.starts_with('-') {
                    return Err("invalid identity file".into());
                }
                args.push("-i".to_owned());
                args.push(key.clone());
            }
            let dest = match user {
                Some(u) if !u.trim().is_empty() => format!("{u}@{host}"),
                _ => host.clone(),
            };
            args.push(dest);
            args.push(zish_bin.clone());
            args.push("-c".to_owned());
            args.push(command.to_owned());
            Ok(("ssh".to_owned(), args))
        }
        RemoteTarget::Container {
            runtime,
            name,
            workdir,
            zish_bin,
        } => {
            if name.trim().is_empty() || name.starts_with('-') || name.chars().any(char::is_whitespace) {
                return Err("invalid container name".into());
            }
            let mut args = vec!["exec".to_owned(), "-i".to_owned()];
            if let Some(ref wd) = workdir {
                if !wd.trim().is_empty() {
                    args.push("-w".to_owned());
                    args.push(wd.clone());
                }
            }
            args.push(name.clone());
            args.push(zish_bin.clone());
            args.push("-c".to_owned());
            args.push(command.to_owned());
            Ok((runtime.binary().to_owned(), args))
        }
        RemoteTarget::QuicHand {
            peer_id,
            addr,
            quic_bin,
            zish_bin,
        } => {
            if peer_id.trim().is_empty()
                || peer_id.starts_with('-')
                || !peer_id.bytes().all(|b| b.is_ascii_alphanumeric())
            {
                return Err("invalid quicnet peer_id".into());
            }
            if addr.trim().is_empty()
                || addr.starts_with('-')
                || addr.chars().any(char::is_whitespace)
                || !addr.contains(':')
            {
                return Err("invalid quicnet addr (expected host:port)".into());
            }
            if quic_bin.trim().is_empty()
                || quic_bin.starts_with('-')
                || quic_bin.chars().any(char::is_whitespace)
            {
                return Err("invalid quicnet binary".into());
            }
            if zish_bin.trim().is_empty()
                || zish_bin.starts_with('-')
                || zish_bin.chars().any(char::is_whitespace)
            {
                return Err("invalid remote zish binary".into());
            }
            Ok((
                quic_bin.clone(),
                vec![
                    "--peer".to_owned(),
                    peer_id.clone(),
                    format!("{peer_id}@{addr}"),
                    "--".to_owned(),
                    zish_bin.clone(),
                    "-c".to_owned(),
                    command.to_owned(),
                ],
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_fail_closed_ssh_and_container_argv() {
        let ssh = RemoteTarget::Ssh {
            host: "atomman.local".into(),
            user: Some("rotko".into()),
            port: Some(2222),
            identity_file: Some("/tmp/ephemeral_key".into()),
            known_hosts_file: Some("/tmp/ephemeral_kh".into()),
            zish_bin: "zish".into(),
        };
        let (prog, args) = build_zish_argv(&ssh, "fq feats --max 5").unwrap();
        assert_eq!(prog, "ssh");
        assert!(args.contains(&"BatchMode=yes".to_owned()));
        assert!(args.contains(&"StrictHostKeyChecking=yes".to_owned()));
        assert!(args.contains(&"UserKnownHostsFile=/tmp/ephemeral_kh".to_owned()));
        assert!(args.contains(&"IdentitiesOnly=yes".to_owned()));
        assert_eq!(args.last().map(String::as_str), Some("fq feats --max 5"));

        let bad = RemoteTarget::Ssh {
            host: "-oProxyCommand=id".into(),
            user: None,
            port: None,
            identity_file: None,
            known_hosts_file: None,
            zish_bin: "zish".into(),
        };
        assert!(build_zish_argv(&bad, "ls").is_err());

        let ctr = RemoteTarget::Container {
            runtime: ContainerRuntime::Podman,
            name: "zish-worker".into(),
            workdir: Some("/work".into()),
            zish_bin: "zish".into(),
        };
        let (cprog, cargs) = build_zish_argv(&ctr, "cnt").unwrap();
        assert_eq!(cprog, "podman");
        assert_eq!(&cargs[..4], &["exec", "-i", "-w", "/work"]);

        let qh = RemoteTarget::QuicHand {
            peer_id: "DU7VWNSGUXDITPUNG6G5YD3JSUL2KGI3Q3UKCQLD5J3MQYJULKRQ".into(),
            addr: "192.168.77.36:4434".into(),
            quic_bin: "quicnet".into(),
            zish_bin: "zish".into(),
        };
        let (qprog, qargs) = build_zish_argv(&qh, "rocminfo").unwrap();
        assert_eq!(qprog, "quicnet");
        assert_eq!(qargs[0], "--peer");
        assert_eq!(qargs[2], "DU7VWNSGUXDITPUNG6G5YD3JSUL2KGI3Q3UKCQLD5J3MQYJULKRQ@192.168.77.36:4434");
        assert_eq!(qargs.last().map(String::as_str), Some("rocminfo"));

        let bad_peer = RemoteTarget::QuicHand {
            peer_id: "-evil".into(),
            addr: "192.168.77.36:4434".into(),
            quic_bin: "quicnet".into(),
            zish_bin: "zish".into(),
        };
        assert!(build_zish_argv(&bad_peer, "ls").is_err());

        let bad_addr = RemoteTarget::QuicHand {
            peer_id: "DU7VWNSG".into(),
            addr: "no-port".into(),
            quic_bin: "quicnet".into(),
            zish_bin: "zish".into(),
        };
        assert!(build_zish_argv(&bad_addr, "ls").is_err());
    }

    #[test]
    fn placement_routes_gpu_build_and_local_ops() {
        assert_eq!(
            decide_placement("rocminfo", Some("9070xt"), Some("bkk07")),
            PlacementDecision::RemoteHand {
                hand: "9070xt".into(),
                reason: "gpu/rocm/container command",
            }
        );
        assert_eq!(
            decide_placement("cargo test --release", Some("9070xt"), Some("bkk07")),
            PlacementDecision::RemoteHand {
                hand: "bkk07".into(),
                reason: "heavy native build command",
            }
        );
        assert_eq!(
            decide_placement("rg foo src/", Some("9070xt"), Some("bkk07")),
            PlacementDecision::Local {
                reason: "fast local operation",
            }
        );
    }
}
