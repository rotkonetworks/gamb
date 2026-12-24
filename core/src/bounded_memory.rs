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
}
