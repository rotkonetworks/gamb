//! First-run and `/login` provider onboarding screen.
//!
//! Lets users connect `gamb` to OpenRouter (1-click PKCE or API key), Venice AI,
//! Anthropic, OpenAI, or a local OpenAI-compatible server without ever forcing
//! Sakana cloud login by default. Key events fold into the pure [`Onboarding`]
//! state machine, which answers with an [`Action`]; [`run`] performs the IO.

use crossterm::event::{Event as CtEvent, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use sakanacode_core::credentials::{self, KeyStore};
use sakanacode_core::login;
use sakanacode_core::providers::{self, Provider};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use super::banner;
use super::fish;
use super::session_picker::Context;
use super::terminal::TerminalGuard;
use super::theme;
use super::ui;
use crate::promotion_credit::PromotionCredit;

/// Completed onboarding choice returned to `tui::runtime`.
#[derive(Clone, Debug)]
pub struct SignedIn {
    pub provider_id: String,
    pub provider_name: String,
    /// `None` for local/loopback servers that need no API key.
    pub store: Option<KeyStore>,
    pub promotion_credit: Option<PromotionCredit>,
}

/// Active onboarding screen.
enum Screen {
    PickProvider {
        selected: usize,
    },
    PickMethod {
        provider: Provider,
        selected: usize,
    },
    Browser {
        provider: Provider,
        url: String,
    },
    Manual {
        provider: Provider,
        input: String,
        back_to_method: bool,
    },
}

/// IO requested by [`Onboarding`].
#[derive(Debug, PartialEq, Eq)]
enum Action {
    /// Use a local/loopback provider immediately with no key prompt.
    SelectLocal { provider: Provider },
    /// Start browser sign-in (OpenRouter PKCE, or Sakana when explicitly requested).
    StartBrowser { provider: Provider },
    /// Abort an in-flight browser sign-in wait.
    CancelBrowser,
    /// Persist an API key for `provider` and finish onboarding.
    StoreKey {
        provider: Provider,
        key: String,
        promotion_credit: Option<PromotionCredit>,
    },
    /// Exit onboarding without changing the active provider.
    Quit,
}

enum BrowserResult {
    Key {
        key: String,
        promotion_credit: Option<PromotionCredit>,
    },
}

/// Pure state machine driving the onboarding screens.
struct Onboarding {
    providers: Vec<Provider>,
    screen: Screen,
    error: Option<String>,
    swim: fish::Swim,
    last_width: u16,
    context: Context,
    browser_unavailable: bool,
}

fn provider_label(p: &Provider) -> &str {
    p.display_name.as_deref().unwrap_or(&p.id)
}

fn has_browser_login(p: &Provider) -> bool {
    p.openrouter_console_url().is_some() || p.sakana_console_url().is_some()
}

fn is_connected(p: &Provider) -> bool {
    p.is_loopback()
        || p.api_key_from_env().is_some()
        || credentials::load_provider_api_key(&p.id).is_some()
}

fn provider_description(p: &Provider) -> String {
    if p.is_loopback() {
        return format!("No API key · {}", p.resolved_base_url());
    }
    if p.id.eq_ignore_ascii_case("openrouter") {
        return "1-click browser login (PKCE) or paste API key · ZEC topup".to_owned();
    }
    if p.id.eq_ignore_ascii_case("venice") {
        return "Private inference · paste API key · ZEC topup".to_owned();
    }
    if let Some(url) = p.api_key_url.as_deref() {
        return format!("Paste API key · {url}");
    }
    if let Some(console) = p.sakana_console_url() {
        return format!("Browser sign-in or paste API key · {console}");
    }
    format!("Paste API key · {}", p.resolved_base_url())
}

fn onboarding_providers(_initial_provider: Option<&str>) -> Vec<Provider> {
    providers::all()
}

// ── transitions ──

impl Onboarding {
    fn new(
        providers: Vec<Provider>,
        initial_provider: Option<&str>,
        context: Context,
        browser_unavailable: bool,
    ) -> Self {
        let selected = initial_provider
            .and_then(|id| {
                providers
                    .iter()
                    .position(|p| p.id.eq_ignore_ascii_case(id))
            })
            .unwrap_or(0);
        Self {
            providers,
            screen: Screen::PickProvider { selected },
            error: None,
            swim: fish::Swim::default(),
            last_width: 80,
            context,
            browser_unavailable,
        }
    }

    fn browser(&mut self, provider: Provider, url: String) {
        self.error = None;
        self.screen = Screen::Browser { provider, url };
    }

    fn fail(&mut self, message: String) {
        self.error = Some(message);
        self.screen = match std::mem::replace(&mut self.screen, Screen::PickProvider { selected: 0 })
        {
            Screen::Browser { provider, .. } | Screen::PickMethod { provider, .. } => {
                Screen::PickMethod {
                    provider,
                    selected: usize::from(self.browser_unavailable),
                }
            }
            Screen::Manual {
                provider,
                back_to_method,
                ..
            } => Screen::Manual {
                provider,
                input: String::new(),
                back_to_method,
            },
            Screen::PickProvider { selected } => Screen::PickProvider { selected },
        };
    }

    fn enter_provider(&mut self, provider: Provider) -> Option<Action> {
        self.error = None;
        if provider.is_loopback() {
            return Some(Action::SelectLocal { provider });
        }
        if has_browser_login(&provider) {
            self.screen = Screen::PickMethod {
                provider,
                selected: usize::from(self.browser_unavailable),
            };
        } else {
            self.screen = Screen::Manual {
                provider,
                input: String::new(),
                back_to_method: false,
            };
        }
        None
    }

    fn provider_index(&self, provider: &Provider) -> usize {
        self.providers
            .iter()
            .position(|p| p.id.eq_ignore_ascii_case(&provider.id))
            .unwrap_or(0)
    }

    fn on_term_event(&mut self, ev: CtEvent) -> Option<Action> {
        match ev {
            // Press only: Kitty-protocol terminals also send Release/Repeat.
            CtEvent::Key(k) if k.kind == KeyEventKind::Press => self.on_key(k),
            CtEvent::Paste(s) => {
                if let Screen::Manual { input, .. } = &mut self.screen {
                    input.push_str(&s);
                }
                None
            }
            _ => None,
        }
    }

    fn on_key(&mut self, key: KeyEvent) -> Option<Action> {
        if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
            return Some(Action::Quit);
        }
        match &mut self.screen {
            Screen::PickProvider { selected } => {
                let len = self.providers.len();
                if len == 0 {
                    return matches!(key.code, KeyCode::Esc).then_some(Action::Quit);
                }
                match key.code {
                    KeyCode::Up => {
                        *selected = selected.checked_sub(1).unwrap_or(len - 1);
                        None
                    }
                    KeyCode::Down => {
                        *selected = (*selected + 1) % len;
                        None
                    }
                    KeyCode::Char(c @ '1'..='9') => {
                        let idx = (c as usize) - ('1' as usize);
                        if idx < len {
                            *selected = idx;
                        }
                        None
                    }
                    KeyCode::Enter => {
                        let provider = self.providers[*selected].clone();
                        self.enter_provider(provider)
                    }
                    KeyCode::Esc => Some(Action::Quit),
                    _ => None,
                }
            }
            Screen::PickMethod { provider, selected } => match key.code {
                KeyCode::Up | KeyCode::Down => {
                    *selected = 1 - *selected;
                    None
                }
                KeyCode::Char(c @ ('1' | '2')) => {
                    *selected = (c as usize) - ('1' as usize);
                    None
                }
                KeyCode::Enter if *selected == 0 => Some(Action::StartBrowser {
                    provider: provider.clone(),
                }),
                KeyCode::Enter => {
                    let provider = provider.clone();
                    self.error = None;
                    self.screen = Screen::Manual {
                        provider,
                        input: String::new(),
                        back_to_method: true,
                    };
                    None
                }
                KeyCode::Esc => {
                    let provider = provider.clone();
                    let idx = self.provider_index(&provider);
                    self.error = None;
                    self.screen = Screen::PickProvider { selected: idx };
                    None
                }
                _ => None,
            },
            Screen::Browser { provider, .. } => match key.code {
                KeyCode::Esc => {
                    let provider = provider.clone();
                    self.error = None;
                    self.screen = Screen::PickMethod {
                        provider,
                        selected: usize::from(self.browser_unavailable),
                    };
                    Some(Action::CancelBrowser)
                }
                _ => None,
            },
            Screen::Manual {
                provider,
                input,
                back_to_method,
            } => match key.code {
                KeyCode::Enter => {
                    let key = input.trim().to_string();
                    if key.is_empty() {
                        self.error = Some("No key entered".to_string());
                        None
                    } else {
                        Some(Action::StoreKey {
                            provider: provider.clone(),
                            key,
                            promotion_credit: None,
                        })
                    }
                }
                KeyCode::Backspace => {
                    input.pop();
                    None
                }
                KeyCode::Esc => {
                    let provider = provider.clone();
                    let back_to_method = *back_to_method;
                    self.error = None;
                    if back_to_method {
                        self.screen = Screen::PickMethod {
                            provider,
                            selected: 1,
                        };
                    } else {
                        let idx = self.provider_index(&provider);
                        self.screen = Screen::PickProvider { selected: idx };
                    }
                    None
                }
                KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    input.push(c);
                    None
                }
                _ => None,
            },
        }
    }
}

// ── render ──

impl Onboarding {
    fn render(&mut self, f: &mut Frame) {
        self.last_width = f.area().width;
        let mut lines = vec![
            blank(),
            fish::line(&self.swim, self.last_width),
            blank(),
            banner::wordmark(Some(crate::update::VERSION)),
            banner::tagline(),
            blank(),
            heading("  Connect gamb to a provider"),
            line(
                "  Choose a cloud provider or local OpenAI-compatible server",
                theme::muted(),
            ),
            blank(),
        ];
        match &self.screen {
            Screen::PickProvider { selected } => self.pick_provider_lines(*selected, &mut lines),
            Screen::PickMethod { provider, selected } => {
                self.pick_method_lines(provider, *selected, &mut lines);
            }
            Screen::Browser { provider, url } => browser_lines(provider, url, &mut lines),
            Screen::Manual {
                provider, input, ..
            } => self.manual_lines(provider, input, &mut lines),
        }
        f.render_widget(Paragraph::new(lines), f.area());
    }

    fn pick_provider_lines(&self, selected: usize, lines: &mut Vec<Line>) {
        for (i, p) in self.providers.iter().enumerate() {
            let badge = if !p.is_loopback() && is_connected(p) {
                " [connected]"
            } else {
                ""
            };
            let title = format!("{}. {}{badge}", i + 1, provider_label(p));
            lines.push(pick_row(i == selected, &title));
            lines.push(Line::from(vec![
                Span::raw(" ".repeat(ui::MARKER_W)),
                Span::styled(provider_description(p), ui::desc_style(i == selected)),
            ]));
            lines.push(blank());
        }
        let leave = match self.context {
            Context::Launch => "quit",
            Context::InSession => "cancel",
        };
        lines.extend(ui::hints(
            &[("↑↓", "browse"), ("enter", "continue"), ("esc", leave)],
            self.last_width as usize,
        ));
        self.error_line(lines);
    }

    fn pick_method_lines(&self, provider: &Provider, selected: usize, lines: &mut Vec<Line>) {
        lines.push(heading(&format!("  {}", provider_label(provider))));
        lines.push(blank());
        let browser_desc = if provider.openrouter_console_url().is_some() {
            "Authorize in your browser (PKCE) and return automatically"
        } else {
            "The console opens and sends the key back here"
        };
        let paste_desc = if let Some(url) = provider.api_key_url.as_deref() {
            format!("Create one at {url}")
        } else if let Some(console) = provider.sakana_console_url() {
            format!("Create one at {console}/api-keys")
        } else {
            "Enter an API key for this provider".to_owned()
        };
        let items = [
            ("1. Sign in with your browser", browser_desc.to_owned()),
            ("2. Paste an API key", paste_desc),
        ];
        for (i, (title, desc)) in items.into_iter().enumerate() {
            lines.push(pick_row(i == selected, title));
            lines.push(Line::from(vec![
                Span::raw(" ".repeat(ui::MARKER_W)),
                Span::styled(desc, ui::desc_style(i == selected)),
            ]));
            lines.push(blank());
        }
        lines.extend(ui::hints(
            &[("↑↓", "browse"), ("enter", "continue"), ("esc", "back")],
            self.last_width as usize,
        ));
        self.error_line(lines);
    }

    fn manual_lines(&self, provider: &Provider, input: &str, lines: &mut Vec<Line>) {
        lines.push(heading(&format!(
            "  Paste your {} API key",
            provider_label(provider)
        )));
        if let Some(url) = provider.api_key_url.as_deref() {
            lines.push(line(&format!("  Get one at {url}"), theme::dim()));
        } else if let Some(console) = provider.sakana_console_url() {
            lines.push(line(
                &format!("  Create one at {console}/api-keys"),
                theme::dim(),
            ));
        }
        if provider.id.eq_ignore_ascii_case("venice")
            || provider.id.eq_ignore_ascii_case("openrouter")
        {
            lines.push(line(
                &format!(
                    "  Top up privately with ZEC: gamb topup {} --zec",
                    provider.id
                ),
                theme::dim(),
            ));
        }
        lines.push(blank());
        lines.push(Line::from(vec![
            Span::styled("  › ", link()),
            Span::styled(input.to_owned(), Style::default().fg(theme::ink())),
            Span::styled("▌", link()),
        ]));
        lines.push(blank());
        lines.extend(ui::hints(
            &[("enter", "save"), ("esc", "back")],
            self.last_width as usize,
        ));
        self.error_line(lines);
    }

    fn error_line(&self, lines: &mut Vec<Line>) {
        if let Some(err) = &self.error {
            lines.push(blank());
            lines.push(Line::styled(
                format!("  {} {err}", theme::glyph::FAIL),
                Style::default().fg(theme::error()),
            ));
        }
    }
}

fn browser_lines(provider: &Provider, url: &str, lines: &mut Vec<Line>) {
    lines.push(heading(&format!(
        "  Finish signing in to {} in your browser",
        provider_label(provider)
    )));
    lines.push(blank());
    lines.push(line(
        "  If the browser did not open, use this link:",
        theme::ink(),
    ));
    lines.push(blank());
    // Indent OUTSIDE the styled span: the underline must hug the URL text.
    lines.push(Line::from(vec![
        Span::raw("    "),
        Span::styled(url.to_owned(), link().add_modifier(Modifier::UNDERLINED)),
    ]));
    lines.push(blank());
    lines.push(line(
        "  Waiting for browser callback…  ·  esc back",
        theme::muted(),
    ));
}

fn pick_row(selected: bool, title: &str) -> Line<'static> {
    Line::from(vec![
        ui::marker(selected),
        Span::styled(title.to_owned(), ui::name_style(selected)),
    ])
}

fn line(text: &str, color: ratatui::style::Color) -> Line<'static> {
    Line::styled(text.to_owned(), Style::default().fg(color))
}
fn blank() -> Line<'static> {
    Line::raw("")
}
fn heading(text: &str) -> Line<'static> {
    Line::styled(
        text.to_owned(),
        Style::default()
            .fg(theme::ink())
            .add_modifier(Modifier::BOLD),
    )
}
fn link() -> Style {
    Style::default().fg(theme::link())
}

// ── run loop ──

/// Run the multi-provider onboarding flow until a provider is selected/signed
/// in or the user leaves.
pub async fn run(
    guard: &mut TerminalGuard,
    term_rx: &mut mpsc::UnboundedReceiver<CtEvent>,
    initial_provider: Option<&str>,
    context: Context,
) -> anyhow::Result<Option<SignedIn>> {
    let providers = onboarding_providers(initial_provider);
    let mut ob = Onboarding::new(
        providers,
        initial_provider,
        context,
        crate::browser_unavailable(),
    );
    let mut wait: Option<(Provider, JoinHandle<anyhow::Result<BrowserResult>>)> = None;
    let mut tick = tokio::time::interval(std::time::Duration::from_millis(90));
    loop {
        guard.draw(|f| ob.render(f))?;

        let action = tokio::select! {
            maybe_ev = term_rx.recv() => match maybe_ev {
                Some(ev) => ob.on_term_event(ev),
                None => return Ok(None),
            },
            _ = tick.tick() => {
                ob.swim.tick(true, fish::roam_bound(ob.last_width));
                None
            }
            res = async { (&mut wait.as_mut().expect("guarded by condition").1).await },
                if wait.is_some() =>
            {
                let (provider, _) = wait.take().expect("guarded by condition");
                match res {
                    Ok(Ok(BrowserResult::Key { key, promotion_credit })) => {
                        Some(Action::StoreKey {
                            provider,
                            key,
                            promotion_credit,
                        })
                    }
                    Ok(Err(e)) => {
                        ob.fail(format!("Sign-in failed: {e:#}"));
                        None
                    }
                    Err(_) => None, // aborted: the user already went back
                }
            }
        };

        match action {
            Some(Action::SelectLocal { provider }) => {
                return Ok(Some(SignedIn {
                    provider_id: provider.id.clone(),
                    provider_name: provider_label(&provider).to_owned(),
                    store: None,
                    promotion_credit: None,
                }));
            }
            Some(Action::StartBrowser { provider }) => {
                if let Some(console) = provider.openrouter_console_url() {
                    match login::OpenRouterPkceLogin::start(console).await {
                        Ok(session) => {
                            let url = session.url.clone();
                            login::open_browser(&url);
                            ob.browser(provider.clone(), url);
                            let handle = tokio::spawn(async move {
                                let key = session.finish().await?;
                                Ok(BrowserResult::Key {
                                    key,
                                    promotion_credit: None,
                                })
                            });
                            wait = Some((provider, handle));
                        }
                        Err(e) => ob.fail(format!("Could not start sign-in: {e:#}")),
                    }
                } else if let Some(console) = provider.sakana_console_url() {
                    match login::BrowserLogin::start(&console).await {
                        Ok(session) => {
                            let url = session.url.clone();
                            login::open_browser(&url);
                            ob.browser(provider.clone(), url);
                            let handle = tokio::spawn(async move {
                                let callback = session.finish().await?;
                                Ok(BrowserResult::Key {
                                    key: callback.api_key,
                                    promotion_credit: PromotionCredit::from_callback(
                                        &callback.extra,
                                    ),
                                })
                            });
                            wait = Some((provider, handle));
                        }
                        Err(e) => ob.fail(format!("Could not start sign-in: {e:#}")),
                    }
                } else {
                    ob.fail(format!(
                        "Could not start sign-in: {}",
                        login::LoginError::ProviderNotSupported
                    ));
                }
            }
            Some(Action::CancelBrowser) => {
                if let Some((_, handle)) = wait.take() {
                    handle.abort();
                }
            }
            Some(Action::StoreKey {
                provider,
                key,
                promotion_credit,
            }) => match credentials::store_provider_api_key(&provider.id, &key) {
                Ok(store) => {
                    return Ok(Some(SignedIn {
                        provider_id: provider.id.clone(),
                        provider_name: provider_label(&provider).to_owned(),
                        store: Some(store),
                        promotion_credit,
                    }));
                }
                Err(e) => ob.fail(format!("Could not save the key: {e:#}")),
            },
            Some(Action::Quit) => {
                if let Some((_, handle)) = wait.take() {
                    handle.abort();
                }
                return Ok(None);
            }
            None => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn k(code: KeyCode) -> CtEvent {
        CtEvent::Key(KeyEvent::new(code, KeyModifiers::NONE))
    }

    fn render_screen(ob: &mut Onboarding, width: u16, height: u16) -> String {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;

        let mut term = Terminal::new(TestBackend::new(width, height)).unwrap();
        term.draw(|f| ob.render(f)).unwrap();
        let buf = term.backend().buffer().clone();
        let mut out = String::new();
        for y in 0..height {
            for x in 0..width {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    fn sample_onboarding(context: Context) -> Onboarding {
        Onboarding::new(onboarding_providers(None), None, context, false)
    }

    #[test]
    fn default_provider_picker_lists_all_providers() {
        let providers = onboarding_providers(None);
        let ids: Vec<&str> = providers.iter().map(|p| p.id.as_str()).collect();
        for want in ["openrouter", "venice", "anthropic", "openai", "gemini", "local", "sakana"] {
            assert!(ids.contains(&want), "missing {want} in {ids:?}");
        }
        assert_eq!(ids.first().copied(), Some("openrouter"));

        let mut ob = sample_onboarding(Context::Launch);
        let screen = render_screen(&mut ob, 90, 40);
        assert!(screen.contains("Connect gamb to a provider"), "{screen}");
        assert!(screen.contains("OpenRouter"), "{screen}");
        assert!(screen.contains("Venice AI"), "{screen}");
        assert!(screen.contains("Anthropic"), "{screen}");
        assert!(screen.contains("OpenAI"), "{screen}");
        assert!(screen.contains("Google Gemini"), "{screen}");
        assert!(screen.contains("Local RX 9070 XT"), "{screen}");
        assert!(screen.contains("sakana.ai"), "{screen}");
        assert!(screen.contains("esc quit") && !screen.contains("esc cancel"), "{screen}");

        let mut in_session = sample_onboarding(Context::InSession);
        assert!(render_screen(&mut in_session, 90, 40).contains("esc cancel"));
    }

    #[test]
    fn local_provider_selects_immediately_without_key_prompt() {
        let providers = onboarding_providers(None);
        let local_idx = providers.iter().position(|p| p.id == "local").unwrap();
        let mut ob = Onboarding::new(providers, None, Context::Launch, false);
        ob.on_term_event(k(KeyCode::Char((b'1' + local_idx as u8) as char)));
        match ob.on_term_event(k(KeyCode::Enter)) {
            Some(Action::SelectLocal { provider }) => assert_eq!(provider.id, "local"),
            other => panic!("expected SelectLocal, got {other:?}"),
        }
    }

    #[test]
    fn openrouter_opens_method_picker_then_manual_paste() {
        let mut ob = sample_onboarding(Context::Launch);
        assert_eq!(ob.on_term_event(k(KeyCode::Enter)), None);
        assert!(matches!(
            &ob.screen,
            Screen::PickMethod { provider, selected: 0 } if provider.id == "openrouter"
        ));
        match ob.on_term_event(k(KeyCode::Enter)) {
            Some(Action::StartBrowser { provider }) => assert_eq!(provider.id, "openrouter"),
            other => panic!("expected StartBrowser, got {other:?}"),
        }

        // Down selects manual paste; Enter opens manual input.
        assert_eq!(ob.on_term_event(k(KeyCode::Down)), None);
        assert_eq!(ob.on_term_event(k(KeyCode::Enter)), None);
        assert!(matches!(
            &ob.screen,
            Screen::Manual { provider, back_to_method: true, .. } if provider.id == "openrouter"
        ));

        // Empty submit errors without action; pasted key trims and saves.
        assert_eq!(ob.on_term_event(k(KeyCode::Enter)), None);
        assert!(ob.error.is_some());
        ob.on_term_event(k(KeyCode::Char('x')));
        ob.on_term_event(k(KeyCode::Backspace));
        ob.on_term_event(CtEvent::Paste(" sk-or-1 ".to_string()));
        match ob.on_term_event(k(KeyCode::Enter)) {
            Some(Action::StoreKey {
                provider,
                key,
                promotion_credit,
            }) => {
                assert_eq!(provider.id, "openrouter");
                assert_eq!(key, "sk-or-1");
                assert_eq!(promotion_credit, None);
            }
            other => panic!("expected StoreKey, got {other:?}"),
        }
    }

    #[test]
    fn api_key_providers_go_directly_to_manual_paste() {
        for id in ["venice", "anthropic", "openai"] {
            let providers = onboarding_providers(None);
            let idx = providers.iter().position(|p| p.id == id).unwrap();
            let mut ob = Onboarding::new(providers, None, Context::Launch, false);
            ob.on_term_event(k(KeyCode::Char((b'1' + idx as u8) as char)));
            assert_eq!(ob.on_term_event(k(KeyCode::Enter)), None);
            assert!(
                matches!(
                    &ob.screen,
                    Screen::Manual { provider, back_to_method: false, .. } if provider.id == id
                ),
                "expected direct Manual screen for {id}"
            );
            if id == "venice" {
                let s = render_screen(&mut ob, 90, 24);
                assert!(s.contains("gamb topup venice --zec"), "{s}");
            }
            // Esc returns directly to PickProvider.
            assert_eq!(ob.on_term_event(k(KeyCode::Esc)), None);
            assert!(matches!(ob.screen, Screen::PickProvider { .. }));
        }
    }

    #[test]
    fn esc_backs_out_and_ctrl_c_quits() {
        let mut ob = sample_onboarding(Context::Launch);
        assert_eq!(ob.on_term_event(k(KeyCode::Esc)), Some(Action::Quit));

        let openrouter = providers::by_id("openrouter").unwrap();
        ob.browser(openrouter.clone(), "http://openrouter.test/auth".to_owned());
        assert_eq!(
            ob.on_term_event(k(KeyCode::Esc)),
            Some(Action::CancelBrowser)
        );
        assert!(matches!(ob.screen, Screen::PickMethod { .. }));

        // Esc from PickMethod returns to PickProvider.
        assert_eq!(ob.on_term_event(k(KeyCode::Esc)), None);
        assert!(matches!(ob.screen, Screen::PickProvider { .. }));

        // Ctrl+C quits from any screen.
        let ctrl_c = CtEvent::Key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));
        assert_eq!(ob.on_term_event(ctrl_c.clone()), Some(Action::Quit));
        ob.browser(openrouter, "http://openrouter.test/auth".to_owned());
        assert_eq!(ob.on_term_event(ctrl_c), Some(Action::Quit));
    }

    #[test]
    fn the_browser_url_underline_hugs_the_url() {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;

        let mut ob = sample_onboarding(Context::Launch);
        let openrouter = providers::by_id("openrouter").unwrap();
        ob.browser(openrouter, "http://openrouter.test/auth".to_string());
        let mut term = Terminal::new(TestBackend::new(80, 24)).unwrap();
        term.draw(|f| ob.render(f)).unwrap();
        let buf = term.backend().buffer().clone();

        let url_y = (0..24)
            .find(|&y| {
                (0..76).any(|x| {
                    (0..4).all(|i| {
                        buf[(x + i, y)].symbol() == "http".get(i as usize..=i as usize).unwrap()
                    })
                })
            })
            .expect("url row on screen");
        assert!(
            !buf[(0, url_y)].modifier.contains(Modifier::UNDERLINED),
            "indent must not be underlined"
        );
        assert!(
            buf[(4, url_y)].modifier.contains(Modifier::UNDERLINED),
            "the url itself must be underlined"
        );
    }

    #[test]
    fn the_fish_drifts_across_frames() {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;

        let header = |ticks: u64| {
            let mut ob = sample_onboarding(Context::Launch);
            for _ in 0..ticks {
                ob.swim.tick(true, fish::roam_bound(80));
            }
            let mut term = Terminal::new(TestBackend::new(80, 8)).unwrap();
            term.draw(|f| ob.render(f)).unwrap();
            let buf = term.backend().buffer().clone();
            (0..80)
                .map(|x| buf[(x, 1)].symbol().to_owned())
                .collect::<String>()
        };
        assert_ne!(header(0), header(4), "the fish must move between ticks");
    }
}
