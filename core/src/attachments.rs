//! Files attached to a user message, kept beside the session's transcript.
//!
//! A frontend copies a file into `<cwd>/.gamb/sessions/<id>.files/` with
//! [`keep`] as it submits the message; the session only reads kept files.
//! Images reach the model as vision parts, other files are named by path.

use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result};
use base64::Engine as _;
use cap_std::ambient_authority;
use cap_std::fs::Dir;
use file_format::FileFormat;
use sha2::{Digest, Sha256};

use crate::client::message::Message;
use crate::constants::path::{GAMB_DIR, LEGACY_SAKANA_DIR, SESSIONS_SUBDIR, SESSION_FILES_SUFFIX};
use crate::pathutils::write_atomic_in_dir;
use crate::protocol::Attachment;

/// Describe a file for a composer's chip. The MIME type comes from the
/// content, not the extension.
pub fn inspect(source: &Path) -> Result<Attachment> {
    let bytes = read(source)?;
    let name = source.file_name().map_or_else(
        || "attachment".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    );
    Ok(describe(
        name,
        &bytes,
        source.to_string_lossy().into_owned(),
    ))
}

/// Copy the named files into the session's folder and return the records
/// pointing at the copies. All files are read first, so a failure keeps none.
pub fn keep(
    cwd: &Path,
    session_id: &str,
    mut attachments: Vec<Attachment>,
) -> Result<Vec<Attachment>> {
    let dir = files_dir(session_id);
    let mut pending = Vec::new();
    for (index, attachment) in attachments.iter().enumerate() {
        if resolve(cwd, session_id, attachment).is_some() {
            continue;
        }
        let source = cwd.join(
            attachment
                .path
                .as_deref()
                .context("attachment names no file")?,
        );
        let bytes = read(&source)?;
        let described = describe(attachment.name.clone(), &bytes, String::new());
        let file = format!("{}-{}", &described.sha256[..8], safe_name(&described.name));
        pending.push((index, file, described, bytes));
    }
    if pending.is_empty() {
        return Ok(attachments);
    }
    // Confined to `cwd`: a symlink on the way cannot take a copy outside it.
    let root = Dir::open_ambient_dir(cwd, ambient_authority())
        .with_context(|| format!("open {}", cwd.display()))?;
    for (index, file, described, bytes) in pending {
        let path = format!("{dir}/{file}");
        write_atomic_in_dir(&root, Path::new(&path), &bytes)
            .with_context(|| format!("keep attachment {path}"))?;
        attachments[index] = Attachment {
            path: Some(path),
            ..described
        };
    }
    Ok(attachments)
}

/// Give a message copied from another session its own copies of the attached
/// files, and point the paths its text names at them, so the copy does not
/// depend on the source session.
pub fn fork(
    source_cwd: &Path,
    source_id: &str,
    cwd: &Path,
    session_id: &str,
    message: &mut Message,
) -> Result<()> {
    for attachment in &mut message.attachments {
        if let Some(file) = resolve(source_cwd, source_id, attachment) {
            attachment.path = Some(file.to_string_lossy().into_owned());
            let kept = keep(cwd, session_id, vec![attachment.clone()])?;
            attachment.clone_from(&kept[0]);
        }
    }
    if let Some(content) = &mut message.content {
        // The source message may name either the current or the legacy
        // `.sakana` folder; the copy always points at the new one.
        for prefix in [GAMB_DIR, LEGACY_SAKANA_DIR] {
            *content = content.replace(
                &format!("{prefix}/{SESSIONS_SUBDIR}/{source_id}.{SESSION_FILES_SUFFIX}/"),
                &format!("{}/", files_dir(session_id)),
            );
        }
    }
    Ok(())
}

/// The kept file of a record: `<cwd>/.gamb/sessions/<id>.files/<name>` (or
/// the pre-rebrand `.sakana` folder) and nothing else, since frontends pass
/// records back from a webview.
pub fn resolve(cwd: &Path, session_id: &str, attachment: &Attachment) -> Option<PathBuf> {
    let path = Path::new(attachment.path.as_deref()?);
    let accepted = [GAMB_DIR, LEGACY_SAKANA_DIR].map(|dir| {
        format!("{dir}/{SESSIONS_SUBDIR}/{session_id}.{SESSION_FILES_SUFFIX}")
    });
    let mut name = accepted
        .into_iter()
        .find_map(|dir| path.strip_prefix(dir).ok())?
        .components();
    matches!(
        (name.next(), name.next()),
        (Some(Component::Normal(_)), None)
    )
    .then(|| cwd.join(path))
}

/// The file as a `data:` URL, for previews: the kept copy, or the file a
/// staged record names.
pub fn data_url(cwd: &Path, session_id: &str, attachment: &Attachment) -> Result<String> {
    let named = Path::new(
        attachment
            .path
            .as_deref()
            .context("attachment names no file")?,
    );
    let path = if named.is_absolute() {
        named.to_path_buf()
    } else {
        resolve(cwd, session_id, attachment).context("not a file of this session")?
    };
    Ok(encode(&attachment.mime, &read(&path)?))
}

/// Load the kept images' bytes for a model request. An image that cannot be
/// read is left out of the request.
pub(crate) fn load_images(cwd: &Path, session_id: &str, attachments: &mut [Attachment]) {
    for attachment in attachments.iter_mut().filter(|a| a.is_image()) {
        let Some(path) = resolve(cwd, session_id, attachment) else {
            continue;
        };
        match read(&path) {
            Ok(bytes) => attachment.data_url = encode(&attachment.mime, &bytes),
            Err(error) => log::warn!("attached image left out of the request: {error:#}"),
        }
    }
}

/// A paragraph naming the kept non-image files to the agent by path; empty
/// when there are none.
pub(crate) fn describe_files(cwd: &Path, session_id: &str, attachments: &[Attachment]) -> String {
    let mut text = String::new();
    for attachment in attachments.iter().filter(|attachment| {
        !attachment.is_image() && resolve(cwd, session_id, attachment).is_some()
    }) {
        let Some(path) = &attachment.path else {
            continue;
        };
        if text.is_empty() {
            text.push_str(
                "\n\nThe user attached the following file(s), at the paths shown relative \
                 to the working directory. Read or convert them with your tools (e.g. \
                 `cat`, `pdftotext`, `pandoc`, `unzip`) as needed; use these paths \
                 directly, do not search the filesystem:",
            );
        }
        let _ = write!(
            text,
            "\n- {} ({}): {path}",
            attachment.name, attachment.mime
        );
    }
    text
}

/// The session's files folder, relative to the working directory.
fn files_dir(session_id: &str) -> String {
    format!("{GAMB_DIR}/{SESSIONS_SUBDIR}/{session_id}.{SESSION_FILES_SUFFIX}")
}

fn encode(mime: &str, bytes: &[u8]) -> String {
    format!(
        "data:{mime};base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

fn read(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).with_context(|| format!("read {}", path.display()))
}

fn describe(name: String, bytes: &[u8], path: String) -> Attachment {
    Attachment {
        name,
        mime: FileFormat::from_bytes(bytes).media_type().to_owned(),
        size: u32::try_from(bytes.len()).unwrap_or(u32::MAX),
        sha256: format!("{:x}", Sha256::digest(bytes)),
        path: Some(path),
        data_url: String::new(),
    }
}

/// The file name keeps its ASCII letters, digits, `.`, `-` and `_`.
fn safe_name(name: &str) -> String {
    let safe: String = name
        .chars()
        .map(|c| match c {
            c if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') => c,
            _ => '_',
        })
        .collect();
    if safe.is_empty() {
        "file".to_owned()
    } else {
        safe
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PNG: &[u8] = b"\x89PNG\r\n\x1a\n";

    fn attachment(mime: &str, path: Option<&str>) -> Attachment {
        Attachment {
            name: "f".into(),
            mime: mime.into(),
            size: 1,
            sha256: String::new(),
            path: path.map(str::to_owned),
            data_url: String::new(),
        }
    }

    #[test]
    fn inspect_describes_the_file_by_content_without_copying_it() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("photo (1).txt");
        std::fs::write(&source, PNG).unwrap();

        let staged = inspect(&source).unwrap();

        assert_eq!(staged.name, "photo (1).txt");
        assert_eq!(staged.mime, "image/png", "content wins over the extension");
        assert_eq!(staged.size, PNG.len() as u32);
        assert_eq!(staged.path.as_deref(), Some(source.to_str().unwrap()));
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn keep_copies_the_files_beside_the_transcript_all_or_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("src").join("photo (1).txt");
        std::fs::create_dir_all(source.parent().unwrap()).unwrap();
        std::fs::write(&source, PNG).unwrap();
        let files_dir = dir.path().join(".gamb/sessions/s1.files");

        // One unreadable file keeps none of them.
        let gone = attachment("image/png", Some("/nowhere/x.png"));
        assert!(keep(dir.path(), "s1", vec![inspect(&source).unwrap(), gone]).is_err());
        assert!(!files_dir.exists());

        let kept = keep(dir.path(), "s1", vec![inspect(&source).unwrap()]).unwrap();
        let path = kept[0].path.clone().unwrap();
        assert_eq!(
            path,
            format!(
                ".gamb/sessions/s1.files/{}-photo__1_.txt",
                &kept[0].sha256[..8]
            )
        );
        assert_eq!(std::fs::read(dir.path().join(&path)).unwrap(), PNG);
        assert_eq!(
            resolve(dir.path(), "s1", &kept[0]),
            Some(dir.path().join(&path))
        );

        // The same file again shares the copy; a kept record is left alone.
        let again = vec![inspect(&source).unwrap(), kept[0].clone()];
        assert_eq!(
            keep(dir.path(), "s1", again).unwrap(),
            [kept[0].clone(), kept[0].clone()]
        );
        assert_eq!(std::fs::read_dir(&files_dir).unwrap().count(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn keep_never_leaves_the_working_directory_through_a_symlink() {
        use std::os::unix::fs::symlink;

        let outside = tempfile::tempdir().unwrap();
        let untouched = outside.path().join("untouched.txt");
        std::fs::write(&untouched, "untouched").unwrap();
        let project = |layout: &dyn Fn(&Path)| {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join("shot.png"), PNG).unwrap();
            layout(dir.path());
            let staged = inspect(&dir.path().join("shot.png")).unwrap();
            let kept = keep(dir.path(), "s1", vec![staged]);
            (dir, kept)
        };
        let name = format!("{}-shot.png", &format!("{:x}", Sha256::digest(PNG))[..8]);

        // A symlink where the copy goes is replaced, not followed.
        let (dir, kept) = project(&|cwd| {
            let files = cwd.join(".gamb/sessions/s1.files");
            std::fs::create_dir_all(&files).unwrap();
            symlink(&untouched, files.join(&name)).unwrap();
        });
        assert_eq!(
            std::fs::read(dir.path().join(kept.unwrap()[0].path.as_deref().unwrap())).unwrap(),
            PNG
        );

        // A folder on the way that leads outside is refused, at any depth.
        for link in [".gamb", ".gamb/sessions", ".gamb/sessions/s1.files"] {
            let (_dir, kept) = project(&|cwd| {
                let link = cwd.join(link);
                std::fs::create_dir_all(link.parent().unwrap()).unwrap();
                symlink(outside.path(), link).unwrap();
            });
            assert!(kept.is_err(), "{link}");
        }

        assert_eq!(std::fs::read_to_string(&untouched).unwrap(), "untouched");
        assert_eq!(std::fs::read_dir(outside.path()).unwrap().count(), 1);
    }

    #[test]
    fn fork_gives_a_copied_message_its_own_files() {
        let source = tempfile::tempdir().unwrap();
        let fork_dir = tempfile::tempdir().unwrap();
        std::fs::write(source.path().join("r e p o r t.pdf"), b"%PDF-1.7").unwrap();
        let kept = keep(
            source.path(),
            "s1",
            vec![inspect(&source.path().join("r e p o r t.pdf")).unwrap()],
        )
        .unwrap();
        let legacy = attachment("image/png", None);
        let mut message = Message::user("read it");
        message.attachments = vec![kept[0].clone(), legacy.clone()];
        message.content = Some(format!(
            "read it{}",
            describe_files(source.path(), "s1", &message.attachments)
        ));

        fork(source.path(), "s1", fork_dir.path(), "s2", &mut message).unwrap();
        std::fs::remove_dir_all(source.path().join(".gamb")).unwrap();

        let copy = &message.attachments[0];
        assert_eq!(copy.name, "r e p o r t.pdf");
        assert_eq!(
            copy.path,
            kept[0]
                .path
                .as_ref()
                .map(|path| path.replace("s1.files", "s2.files"))
        );
        assert_eq!(
            std::fs::read(resolve(fork_dir.path(), "s2", copy).unwrap()).unwrap(),
            b"%PDF-1.7"
        );
        assert_eq!(message.attachments[1], legacy);
        assert!(message
            .content
            .unwrap()
            .ends_with(copy.path.as_deref().unwrap()));
    }

    #[test]
    fn resolve_accepts_only_a_file_of_the_session() {
        let cwd = Path::new("/w");
        // New records live under `.gamb`; pre-rebrand ones still resolve.
        for kept in [
            ".gamb/sessions/s1.files/ab-x.png",
            ".sakana/sessions/s1.files/ab-x.png",
        ] {
            assert_eq!(
                resolve(cwd, "s1", &attachment("image/png", Some(kept))),
                Some(PathBuf::from(format!("/w/{kept}")))
            );
        }
        for rejected in [
            "src/main.rs",
            "../x",
            "/etc/x",
            ".gamb/sessions/s1.files",
            ".gamb/sessions/s1.files/link/x.png",
            ".gamb/sessions/s1.files/../s1.jsonl",
            ".gamb/sessions/s2.files/ab-x.png",
            ".sakana/sessions/s2.files/ab-x.png",
        ] {
            assert_eq!(
                resolve(cwd, "s1", &attachment("image/png", Some(rejected))),
                None,
                "{rejected}"
            );
        }
        assert_eq!(resolve(cwd, "s1", &attachment("image/png", None)), None);
        assert_eq!(
            resolve(
                cwd,
                "s2",
                &attachment("image/png", Some(".gamb/sessions/s1.files/ab-x.png"))
            ),
            None,
            "another session's file"
        );
    }

    #[test]
    fn kept_images_are_loaded_for_a_request_and_other_kept_files_named() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("shot.png"), PNG).unwrap();
        std::fs::write(dir.path().join("r.pdf"), b"%PDF-1.7").unwrap();
        let inspect = |name: &str| inspect(&dir.path().join(name)).unwrap();
        // Other bytes than "shot.png", so "lost.png" gets its own kept copy.
        std::fs::write(dir.path().join("lost.png"), [PNG, b"IHDR"].concat()).unwrap();
        let mut all = keep(
            dir.path(),
            "s",
            vec![inspect("shot.png"), inspect("r.pdf"), inspect("lost.png")],
        )
        .unwrap();
        std::fs::remove_file(resolve(dir.path(), "s", &all[2]).unwrap()).unwrap();
        // Neither a record without a file nor one that was never kept is used.
        all.push(attachment("image/png", None));
        all.push(attachment("image/png", Some("/tmp/shot.png")));
        all.push(attachment("application/pdf", Some("/tmp/r.pdf")));

        load_images(dir.path(), "s", &mut all);
        assert_eq!(all[0].data_url, encode("image/png", PNG));
        assert!(
            all[1..].iter().all(|other| other.data_url.is_empty()),
            "only a kept, readable image is loaded"
        );

        let text = describe_files(dir.path(), "s", &all);
        assert!(text.starts_with("\n\nThe user attached"), "{text}");
        assert!(
            text.ends_with(&format!(
                "\n- r.pdf (application/pdf): {}",
                all[1].path.as_deref().unwrap()
            )),
            "{text}"
        );
        assert_eq!(text.matches("\n- ").count(), 1, "{text}");
        assert_eq!(describe_files(dir.path(), "s", &[]), "");
    }

    #[test]
    fn data_url_reads_the_named_file_before_keeping_and_the_copy_after() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("pixel.png");
        std::fs::write(&source, PNG).unwrap();
        let expected = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(PNG)
        );

        let staged = inspect(&source).unwrap();
        assert_eq!(data_url(dir.path(), "s", &staged).unwrap(), expected);
        let kept = keep(dir.path(), "s", vec![staged]).unwrap();
        std::fs::remove_file(&source).unwrap();
        assert_eq!(data_url(dir.path(), "s", &kept[0]).unwrap(), expected);

        assert!(data_url(dir.path(), "s", &attachment("image/png", None)).is_err());
        assert!(
            data_url(
                dir.path(),
                "s",
                &attachment("text/plain", Some("Cargo.toml"))
            )
            .is_err(),
            "a relative path is only ever a kept file"
        );
    }
}
