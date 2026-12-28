//! `/logout` — remove the stored API key.

use super::super::env_key_note;
use super::App;

/// Remove the stored key and close the app.
///
/// The live client holds its key in memory, so a session left running
/// would keep answering — closing is the only honest sign-out (and, like
/// `/exit`, allowed mid-turn). The notes print AFTER the terminal is restored
/// (`tui::run` drains [`App::take_exit_notes`]), so they land in the shell,
/// not the vanished alt screen. Touches the real credential vault, so no test
/// drives this path.
pub(super) fn run(app: &mut App, _args: &str) {
    let provider_id = app.provider().map(str::to_owned);
    let provider = provider_id
        .as_deref()
        .and_then(sakanacode_core::providers::by_id)
        .unwrap_or_else(|| sakanacode_core::providers::active().clone());
    let deleted = match provider_id.as_deref() {
        Some(id) => sakanacode_core::credentials::delete_provider_api_key(id),
        None => sakanacode_core::credentials::delete_api_key(),
    };
    match deleted {
        Ok(true) => {
            app.should_quit = true;
            app.exit_notes
                .push("Logged out. Key removed from this machine.".to_string());
            if let Some(url) = provider.api_key_url.as_deref() {
                app.exit_notes.push(format!(
                    "To revoke the key server-side, manage it at {url}"
                ));
            }
            if let Some(note) = env_key_note(provider_id.as_deref()) {
                app.exit_notes.push(note);
            }
        }
        Ok(false) => app.note("· Not signed in — no key is stored".to_string()),
        Err(e) => app.note(format!("· Sign-out failed: {e:#}")),
    }
}
