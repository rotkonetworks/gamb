//! `gamb topup` — Venice AI & OpenRouter credit top-ups (including Zcash via
//! `https://checkout.rozo.ai/zec` and Coinbase payment links).

use std::io::Write;
use std::process::{Command, Stdio};

use anyhow::{bail, Result};
use sakanacode_core::providers;

const ROZO_ZEC_URL: &str = "https://checkout.rozo.ai/zec";
const ROZO_SERVICES_URL: &str = "https://checkout.rozo.ai/services";

/// Validate that a payment link points at `payments.coinbase.com`.
pub fn is_valid_coinbase_payment_link(raw: &str) -> bool {
    let trimmed = raw.trim();
    let Some(rest) = trimmed
        .strip_prefix("https://payments.coinbase.com/")
        .or_else(|| trimmed.strip_prefix("http://payments.coinbase.com/"))
    else {
        return false;
    };
    !rest.is_empty()
}

/// Run `gamb topup [service] [--zec] [--link <url>] [--no-open]`.
pub async fn run(
    service: Option<&str>,
    zec: bool,
    link: Option<&str>,
    no_open: bool,
) -> Result<()> {
    let target = service
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_else(|| "venice".to_owned());

    let (label, billing_url, provider_id) = match target.as_str() {
        "venice" | "venice.ai" => ("Venice AI", "https://venice.ai/settings/api", "venice"),
        "openrouter" | "or" => ("OpenRouter", "https://openrouter.ai/credits", "openrouter"),
        other => bail!("unknown topup service `{other}` (expected `venice` or `openrouter`)"),
    };

    // Show live OpenRouter credits balance when a key is available.
    if provider_id == "openrouter" {
        if let Some(p) = providers::by_id("openrouter") {
            let key = p
                .api_key_from_env()
                .or_else(|| sakanacode_core::credentials::load_provider_api_key(&p.id))
                .unwrap_or_default();
            if !key.is_empty() {
                let quota = p.quota(&key).await;
                if let Some(payg) = quota.pay_as_you_go {
                    let usd = payg.available_amount_micro_usd as f64 / 1_000_000.0;
                    println!("OpenRouter balance: ${usd:.4}");
                }
            }
        }
    }

    let checkout_url = if zec { ROZO_ZEC_URL } else { ROZO_SERVICES_URL };

    if let Some(raw_link) = link {
        let trimmed = raw_link.trim();
        if !is_valid_coinbase_payment_link(trimmed) {
            bail!(
                "invalid Coinbase payment link `{trimmed}` (expected https://payments.coinbase.com/...)"
            );
        }
        let copied = copy_to_clipboard(trimmed);
        println!("Coinbase payment link validated for {label}:");
        println!("  {trimmed}");
        if copied {
            println!("Copied link to clipboard.");
        }
        println!();
        if zec {
            println!("Zcash (ZEC) via ROZO Checkout (web-only route):");
            println!("  1. Paste the Coinbase payment link at {checkout_url}");
            println!("  2. Send the exact ZEC amount shown to complete the {label} top-up.");
        } else {
            println!("Pay with USDC/USDT/ETH/SOL/BTC-LN via ROZO Checkout:");
            println!("  1. Open {checkout_url} (or use `@rozoai/checkout` CLI/MCP).");
            println!("  2. Paste the Coinbase payment link to quote and pay.");
        }
        if !no_open {
            sakanacode_core::login::open_browser(checkout_url);
        }
        return Ok(());
    }

    println!("{label} top-up{}", if zec { " (Zcash / ZEC)" } else { "" });
    println!("  1. Generate a crypto / Coinbase payment link at:");
    println!("       {billing_url}");
    println!("     (Tip: OpenRouter also supports 1-click PKCE login; Venice also supports x402 USDC on Base/Solana and VVV->DIEM.)");
    println!("  2. Pay the Coinbase link with {} at:", if zec { "ZEC" } else { "crypto" });
    println!("       {checkout_url}");
    println!(
        "     Or re-run: gamb topup {provider_id}{} --link <https://payments.coinbase.com/...>",
        if zec { " --zec" } else { "" }
    );
    if !no_open {
        sakanacode_core::login::open_browser(billing_url);
    }
    Ok(())
}

/// Format a concise hint string for the TUI `/topup` slash command.
pub fn tui_summary(service: Option<&str>) -> String {
    let target = service
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_else(|| "venice".to_owned());
    match target.as_str() {
        "openrouter" | "or" => format!(
            "OpenRouter top-up (ZEC via ROZO):\n\
             1. Create a Coinbase payment link at https://openrouter.ai/credits\n\
             2. Pay with ZEC at {ROZO_ZEC_URL}\n\
             CLI: `gamb topup openrouter --zec --link <coinbase_url>`"
        ),
        _ => format!(
            "Venice AI top-up (ZEC via ROZO):\n\
             1. Create a Coinbase payment link at https://venice.ai/settings/api\n\
             2. Pay with ZEC at {ROZO_ZEC_URL}\n\
             CLI: `gamb topup venice --zec --link <coinbase_url>`\n\
             (Venice also supports x402 USDC on Base/Solana and VVV->DIEM staking.)"
        ),
    }
}

fn copy_to_clipboard(text: &str) -> bool {
    for (cmd, args) in [
        ("wl-copy", &[][..]),
        ("xclip", &["-selection", "clipboard"][..]),
        ("xsel", &["--clipboard", "--input"][..]),
    ] {
        let Ok(mut child) = Command::new(cmd)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        else {
            continue;
        };
        if let Some(mut stdin) = child.stdin.take() {
            if stdin.write_all(text.as_bytes()).is_ok() {
                drop(stdin);
                if child.wait().is_ok_and(|s| s.success()) {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_coinbase_payment_links() {
        assert!(is_valid_coinbase_payment_link(
            "https://payments.coinbase.com/payment-links/pl_abc123"
        ));
        assert!(is_valid_coinbase_payment_link(
            "https://payments.coinbase.com/payment-sessions/paymentSession_xyz"
        ));
        assert!(!is_valid_coinbase_payment_link("https://evil.example/pl_1"));
        assert!(!is_valid_coinbase_payment_link("https://payments.coinbase.com/"));
        assert!(!is_valid_coinbase_payment_link("not a url"));
    }
}
