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
}

fn default_zish() -> String {
    "zish".to_owned()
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
            identity_file: None,
            zish_bin: "zish".into(),
        };
        let (prog, args) = build_zish_argv(&ssh, "fq feats --max 5").unwrap();
        assert_eq!(prog, "ssh");
        assert!(args.contains(&"BatchMode=yes".to_owned()));
        assert!(args.contains(&"StrictHostKeyChecking=yes".to_owned()));
        assert_eq!(args.last().map(String::as_str), Some("fq feats --max 5"));

        let bad = RemoteTarget::Ssh {
            host: "-oProxyCommand=id".into(),
            user: None,
            port: None,
            identity_file: None,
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
    }
}
