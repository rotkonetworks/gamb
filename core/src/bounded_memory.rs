//! Bounded fail-loud persistent memory (`hermes` pattern).
//!
//! Keeps curated KV-cache-friendly memory files strictly capped:
//! `MEMORY.md` (2,200 chars) and `USER.md` (1,375 chars). Over-limit writes fail
//! loudly rather than silently truncating or evicting facts. Unbounded history
//! belongs in [`crate::memory_index`].

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Hard character limit for `MEMORY.md`.
pub const MEMORY_MAX_CHARS: usize = 2_200;
/// Hard character limit for `USER.md`.
pub const USER_MAX_CHARS: usize = 1_375;

/// Bounded curated memory slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemorySlot {
    Memory,
    User,
}

impl MemorySlot {
    pub const fn filename(self) -> &'static str {
        match self {
            Self::Memory => "MEMORY.md",
            Self::User => "USER.md",
        }
    }

    pub const fn max_chars(self) -> usize {
        match self {
            Self::Memory => MEMORY_MAX_CHARS,
            Self::User => USER_MAX_CHARS,
        }
    }
}

/// Errors returned when reading or writing bounded memory files.
#[derive(Debug)]
pub enum BoundedMemoryError {
    ExceedsCap {
        slot: MemorySlot,
        chars: usize,
        limit: usize,
    },
    InvalidScope(String),
    PermissionDenied {
        writer: String,
        target: String,
    },
    Io(std::io::Error),
}

impl From<std::io::Error> for BoundedMemoryError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

fn slot_path(root: &Path, slot: MemorySlot) -> PathBuf {
    root.join(slot.filename())
}

/// Read the current curated memory text (`""` if absent).
pub fn read_bounded(root: &Path, slot: MemorySlot) -> std::io::Result<String> {
    match std::fs::read_to_string(slot_path(root, slot)) {
        Ok(s) => Ok(s),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(e) => Err(e),
    }
}

/// Atomically replace a bounded memory file, failing loudly if `content` exceeds its cap.
pub fn write_bounded(root: &Path, slot: MemorySlot, content: &str) -> Result<(), BoundedMemoryError> {
    let chars = content.chars().count();
    let limit = slot.max_chars();
    if chars > limit {
        return Err(BoundedMemoryError::ExceedsCap { slot, chars, limit });
    }
    std::fs::create_dir_all(root)?;
    let target = slot_path(root, slot);
    let tmp = root.join(format!(".{}.tmp", slot.filename()));
    let mut file = File::create(&tmp)?;
    file.write_all(content.as_bytes())?;
    file.sync_all()?;
    std::fs::rename(&tmp, &target)?;
    Ok(())
}


/// Scoped memory namespace shared between SakanaCode-spawned and standalone `zish` ensembles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryScope {
    /// `~/.zish/memory/USER.md` — human operator / SakanaCode only.
    OperatorUser,
    /// `~/.zish/memory/ensembles/<id>/MEMORY.md` — owned by `<id>`.
    Ensemble(String),
}

fn valid_ensemble_id(id: &str) -> bool {
    !id.is_empty() && !id.contains('/') && !id.contains("..") && !id.contains('\0')
}

/// Default root directory: `~/.zish`.
pub fn default_zish_home() -> Option<PathBuf> {
    Some(dirs::home_dir()?.join(".zish"))
}

/// Resolve the directory and slot for a scoped memory target under `zish_home`.
pub fn resolve_scope(
    zish_home: &Path,
    scope: &MemoryScope,
) -> Result<(PathBuf, MemorySlot), BoundedMemoryError> {
    match scope {
        MemoryScope::OperatorUser => Ok((zish_home.join("memory"), MemorySlot::User)),
        MemoryScope::Ensemble(id) => {
            if !valid_ensemble_id(id) {
                return Err(BoundedMemoryError::InvalidScope(id.clone()));
            }
            Ok((
                zish_home.join("memory").join("ensembles").join(id),
                MemorySlot::Memory,
            ))
        }
    }
}

/// Read scoped memory text (`""` when absent).
pub fn read_scoped(zish_home: &Path, scope: &MemoryScope) -> Result<String, BoundedMemoryError> {
    let (dir, slot) = resolve_scope(zish_home, scope)?;
    Ok(read_bounded(&dir, slot)?)
}

/// Write scoped memory enforcing single-writer ownership and hard char caps.
pub fn write_scoped(
    zish_home: &Path,
    scope: &MemoryScope,
    writer_id: &str,
    is_human_operator: bool,
    content: &str,
) -> Result<(), BoundedMemoryError> {
    match scope {
        MemoryScope::OperatorUser => {
            if !is_human_operator {
                return Err(BoundedMemoryError::PermissionDenied {
                    writer: writer_id.to_owned(),
                    target: "USER.md".to_owned(),
                });
            }
        }
        MemoryScope::Ensemble(target_id) => {
            if !is_human_operator && writer_id != target_id {
                return Err(BoundedMemoryError::PermissionDenied {
                    writer: writer_id.to_owned(),
                    target: target_id.clone(),
                });
            }
        }
    }
    let (dir, slot) = resolve_scope(zish_home, scope)?;
    write_bounded(&dir, slot, content)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_hard_cap_and_preserves_existing_file_on_overflow() {
        let dir = tempfile::tempdir().unwrap();
        write_bounded(dir.path(), MemorySlot::User, "prefer zero python").unwrap();
        let too_big = "x".repeat(USER_MAX_CHARS + 1);
        let err = write_bounded(dir.path(), MemorySlot::User, &too_big).unwrap_err();
        assert!(matches!(
            err,
            BoundedMemoryError::ExceedsCap {
                slot: MemorySlot::User,
                chars,
                limit: USER_MAX_CHARS,
            } if chars == USER_MAX_CHARS + 1
        ));
        assert_eq!(
            read_bounded(dir.path(), MemorySlot::User).unwrap(),
            "prefer zero python"
        );
    }

    #[test]
    fn enforces_single_writer_ownership_across_scopes() {
        let home = tempfile::tempdir().unwrap();
        let user_scope = MemoryScope::OperatorUser;
        let a_scope = MemoryScope::Ensemble("worker-a".into());

        // Worker cannot mutate operator USER.md or another ensemble's MEMORY.md.
        assert!(matches!(
            write_scoped(home.path(), &user_scope, "worker-a", false, "hijack"),
            Err(BoundedMemoryError::PermissionDenied { .. })
        ));
        assert!(matches!(
            write_scoped(home.path(), &a_scope, "worker-b", false, "bleed"),
            Err(BoundedMemoryError::PermissionDenied { .. })
        ));
        assert!(matches!(
            resolve_scope(home.path(), &MemoryScope::Ensemble("../escape".into())),
            Err(BoundedMemoryError::InvalidScope(_))
        ));

        // Authorized operator and owner succeed.
        write_scoped(home.path(), &user_scope, "human", true, "zero python").unwrap();
        write_scoped(home.path(), &a_scope, "worker-a", false, "local note").unwrap();
        assert_eq!(read_scoped(home.path(), &user_scope).unwrap(), "zero python");
        assert_eq!(read_scoped(home.path(), &a_scope).unwrap(), "local note");
    }
}
