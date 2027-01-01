#!/usr/bin/env node
/**
 * gamb-gemini-cdp-bridge — SidecarKind::CdpBrowser stdio worker.
 *
 * Reads a single JSON-line BridgeRequest on stdin, attaches to an already-running
 * Chromium instance over CDP (--remote-debugging-port=9222), sends the prompt to
 * gemini.google.com, waits for generation to stabilize, and prints a single
 * JSON-line BridgeResponse on stdout.
 *
 * Headless / background only: this bridge NEVER launches a browser and NEVER
 * opens or brings a window to the front (no bringToFront, no new window). It
 * attaches with puppeteer.connect({ browserURL }) to a Chromium the user has
 * already started, preferably headlessly, e.g.:
 *
 *   chromium --headless=new --remote-debugging-port=9222 \
 *     --user-data-dir="$HOME/.config/chromium-gamb"
 *
 * The profile must already be logged in (log in once on a visible launch; the
 * login persists in that profile). The bridge reuses an existing page — it
 * prefers a page whose URL starts with https://gemini.google.com — and only
 * errors (never creates a visible window) if no page is available. Consent /
 * approval modals in that session are auto-allowed when the request's
 * `auto_allow` field is not `false` (default: on); auth/CAPTCHA pages are
 * never bypassed.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function readStdin() {
  return new Promise((resolve, reject) => {
    let data = "";
    process.stdin.setEncoding("utf8");
    process.stdin.on("data", (chunk) => {
      data += chunk;
    });
    process.stdin.on("end", () => resolve(data.trim()));
    process.stdin.on("error", reject);
  });
}

function loadSelectors(customPath) {
  const target = customPath || path.join(__dirname, "selectors.default.json");
  return JSON.parse(fs.readFileSync(target, "utf8"));
}

async function findFirst(page, selectorList, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    for (const sel of selectorList) {
      const handle = await page.$(sel);
      if (handle) return { sel, handle };
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`No matching selector found: ${selectorList.join(" | ")}`);
}

async function isAnyVisible(page, selectorList) {
  for (const sel of selectorList) {
    const visible = await page
      .$eval(sel, (el) => {
        const rect = el.getBoundingClientRect();
        return rect.width > 0 && rect.height > 0;
      })
      .catch(() => false);
    if (visible) return true;
  }
  return false;
}

function isAuthBlockedUrl(url) {
  return /accounts\.google\.com|recaptcha|captcha|signin/i.test(url || "");
}

// Negative phrases checked FIRST: never click a button whose label suggests
// denying/blocking/cancelling, even if it also contains an allow phrase.
const CONSENT_NEGATIVE = ["don't", "do not", "deny", "block", "cancel", "reject", "disallow", "never allow"];

/**
 * Dismiss a consent/approval dialog on `page`, clicking only positive
 * allow/confirm buttons (never "Don't allow" / Deny / Block / Cancel).
 *
 * `selectors` may provide `consentAllow` (CSS list), `consentAllowTexts`
 * (preferred phrases, in order), `consentDismiss` (CSS list) and
 * `consentDismissTexts` for benign interstitials. The DOM search is done in
 * page.evaluate so visibility and label matching stay in the page; the
 * negative list is consulted before any positive match. Returns true when a
 * button was clicked.
 */
async function dismissConsent(page, selectors) {
  const allowTexts = selectors.consentAllowTexts || [];
  const dismissTexts = selectors.consentDismissTexts || [];
  try {
    return await page.evaluate(
      ({ allowTexts, dismissTexts, negative, allowSelectors, dismissSelectors }) => {
        const isVisible = (el) => {
          const rect = el.getBoundingClientRect();
          const style = getComputedStyle(el);
          return rect.width > 0 &&
            rect.height > 0 &&
            style.visibility !== "hidden" &&
            style.display !== "none" &&
            style.opacity !== "0";
        };
        const labelOf = (el) =>
          (el.getAttribute("aria-label") || el.innerText || el.textContent || "").trim();
        // 1) Positive text match on a visible button, most specific first.
        //    Negative labels are rejected first, so "Don't allow" never wins.
        const candidates = Array.from(
          document.querySelectorAll("button, [role='button'], input[type='button'], input[type='submit']"),
        ).filter(isVisible);
        for (const phrase of [...allowTexts, ...dismissTexts]) {
          const needle = phrase.toLowerCase();
          const hit = candidates.find((el) => {
            const label = labelOf(el).toLowerCase();
            if (!label.includes(needle)) return false;
            return !negative.some((n) => label.includes(n));
          });
          if (hit) { hit.click(); return true; }
        }
        // 2) CSS selector fallback (also guarded against negative labels).
        for (const sel of [...allowSelectors, ...dismissSelectors]) {
          for (const el of Array.from(document.querySelectorAll(sel)).filter(isVisible)) {
            if (negative.some((n) => labelOf(el).toLowerCase().includes(n))) continue;
            el.click();
            return true;
          }
        }
        return false;
      },
      {
        allowTexts,
        dismissTexts,
        negative: CONSENT_NEGATIVE,
        allowSelectors: selectors.consentAllow || [],
        dismissSelectors: selectors.consentDismiss || [],
      },
    );
  } catch {
    return false; // Page navigating / closed — caller polls again.
  }
}

// Poll dismissConsent every 500ms (with an initial immediate attempt) and
// return as soon as a click lands, otherwise after one 500ms window.
// No-op when auto_allow is disabled.
async function dismissConsentLoop(page, selectors, autoAllow) {
  if (!autoAllow) return false;
  const deadline = Date.now() + 500;
  while (Date.now() <= deadline) {
    if (await dismissConsent(page, selectors)) return true;
    await new Promise((r) => setTimeout(r, 500));
  }
  return false;
}

/** Extract a unified diff from raw response text (fenced block or bare diff). */
function extractPatchFromText(text) {
  if (!text) return null;
  const fenced = text.match(/```(?:diff|patch)[^\n]*\n([\s\S]*?)```/i);
  if (fenced && /diff --git |^--- a\/|^\+\+\+ b\//m.test(fenced[1])) {
    return fenced[1].endsWith("\n") ? fenced[1] : `${fenced[1]}\n`;
  }
  const idx = text.indexOf("diff --git ");
  if (idx >= 0) {
    const raw = text.slice(idx);
    return raw.endsWith("\n") ? raw : `${raw}\n`;
  }
  return null;
}

async function readLatestResponse(page, selectors) {
  return page.evaluate(
    ({ responseBlocks, patchCodeBlocks }) => {
      let nodes = [];
      for (const sel of responseBlocks) {
        const found = Array.from(document.querySelectorAll(sel));
        if (found.length > 0) {
          nodes = found;
          break;
        }
      }
      if (nodes.length === 0) {
        return { count: 0, text: "", patches: [] };
      }
      const last = nodes[nodes.length - 1];
      const text = (last.innerText || "").trim();
      const patches = [];
      const seen = new Set();
      // Collect every patch-like code block in the last response (no early
      // break on the first selector), de-duplicated.
      for (const sel of [...patchCodeBlocks, "pre code"]) {
        for (const codeEl of Array.from(last.querySelectorAll(sel))) {
          const raw = (codeEl.innerText || "").replace(/\r\n/g, "\n");
          if (raw.includes("diff --git ") || (raw.includes("--- a/") && raw.includes("+++ b/"))) {
            const norm = raw.endsWith("\n") ? raw : `${raw}\n`;
            if (!seen.has(norm)) { seen.add(norm); patches.push(norm); }
          }
        }
      }
      return { count: nodes.length, text, patches };
    },
    {
      responseBlocks: selectors.responseBlocks,
      patchCodeBlocks: selectors.patchCodeBlocks,
    },
  );
}

async function insertPrompt(page, composerHandle, prompt) {
  await composerHandle.focus();
  // Use execCommand('insertText') or textContent + input event so Angular's
  // reactive form state updates cleanly without slow per-keystroke typing.
  const inserted = await page.evaluate(
    (el, text) => {
      el.focus();
      if (el.tagName === "TEXTAREA" || el.tagName === "INPUT") {
        el.value = text;
        el.dispatchEvent(new Event("input", { bubbles: true }));
        return true;
      }
      const ok = document.execCommand("insertText", false, text);
      if (!ok) {
        el.textContent = text;
        el.dispatchEvent(new InputEvent("input", { bubbles: true, data: text }));
      }
      return true;
    },
    composerHandle,
    prompt,
  );
  if (!inserted) {
    await page.keyboard.type(prompt, { delay: 1 });
  }
}

async function runBridge(req) {
  let puppeteer;
  try {
    ({ default: puppeteer } = await import("puppeteer-core"));
  } catch (err) {
    throw new Error(
      `puppeteer-core not installed; run 'npm install' in ${__dirname}: ${err.message}`,
    );
  }

  const selectors = loadSelectors(req.selectors_path);
  const browser = await puppeteer.connect({
    browserURL: req.cdp_endpoint,
    defaultViewport: null,
  });

  try {
    // `auto_allow` (BridgeRequest field, default true) gates consent-modal
    // auto-approval. Only ever set to `false` explicitly.
    const autoAllow = req.auto_allow !== false;
    const targetUrl = req.conversation_url || req.target_url;
    // Reuse an existing page only (never launch/open a window). Prefer a
    // gemini.google.com page; otherwise reuse the first existing page.
    let page = (await browser.pages()).find((p) => p.url().startsWith("https://gemini.google.com"));
    if (!page) {
      const existing = await browser.pages();
      if (existing.length === 0) {
        throw new Error(
          "No existing Chromium page to attach to: launch Chromium headlessly " +
            "with --headless=new --remote-debugging-port=9222 " +
            "--user-data-dir=$HOME/.config/chromium-gamb and log in once.",
        );
      }
      page = existing[0];
    }
    if (isAuthBlockedUrl(page.url())) {
      throw new Error(
        "Gemini requires login / CAPTCHA: log in once on a visible launch " +
          "(chromium --remote-debugging-port=9222 --user-data-dir=$HOME/.config/chromium-gamb), " +
          "then relaunch with --headless=new. The bridge never bypasses auth.",
      );
    }

    if (page.url() !== targetUrl) {
      await page.goto(targetUrl, { waitUntil: "domcontentloaded", timeout: 45000 });
    }

    // Auth guard after navigation, then clear any pre-existing consent
    // interstitial before sending.
    if (isAuthBlockedUrl(page.url())) {
      throw new Error(
        "Gemini requires login / CAPTCHA: log in once on a visible launch " +
          "(chromium --remote-debugging-port=9222 --user-data-dir=$HOME/.config/chromium-gamb), " +
          "then relaunch with --headless=new. The bridge never bypasses auth.",
      );
    }
    await dismissConsent(page, selectors);

    const { handle: composer } = await findFirst(page, selectors.composer, 20000);
    const before = await readLatestResponse(page, selectors);

    await insertPrompt(page, composer, req.prompt);
    await new Promise((r) => setTimeout(r, 300));
    await dismissConsent(page, selectors);

    // Prefer clicking the send button; fall back to Enter.
    const sendBtn = await findFirst(page, selectors.sendButton, 4000).catch(() => null);
    if (sendBtn) {
      await sendBtn.handle.click();
    } else {
      await page.keyboard.press("Enter");
    }

    const timeoutMs = Math.max(15000, (req.timeout_secs || 300) * 1000);
    const deadline = Date.now() + timeoutMs;
    let lastText = "";
    let stableTicks = 0;
    let latest = { count: before.count, text: "", patches: [] };

    while (Date.now() < deadline) {
      // Re-run consent dismissal between every poll (500ms) — a modal can
      // appear mid-generation and freeze the response in an existing node.
      await dismissConsentLoop(page, selectors, autoAllow);
      const generating = await isAnyVisible(page, selectors.stopButton);
      latest = await readLatestResponse(page, selectors);

      // Text change also counts as a new response: a consent-interrupted
      // answer renders into an existing node, so count may not increase.
      const hasNewResponse =
        latest.count > before.count || (latest.text.length > 0 && latest.text !== before.text);

      if (hasNewResponse && !generating) {
        if (latest.text === lastText && latest.text.length > 0) {
          stableTicks += 1;
          if (stableTicks >= 3) break;
        } else {
          lastText = latest.text;
          stableTicks = 0;
        }
      } else {
        lastText = latest.text;
        stableTicks = 0;
      }
    }

    // Final sweep: one last consent dismissal, re-read everything (ALL
    // `pre code` blocks in the last response), then fall back to scanning
    // the raw `text` for a ```diff / ```patch fence or a bare `diff --git`
    // so `patches` is populated even when the diff is plain markdown text.
    await dismissConsent(page, selectors);
    latest = await readLatestResponse(page, selectors).catch(() => latest);
    if (latest.patches.length === 0) {
      const fromText = extractPatchFromText(latest.text);
      if (fromText) latest.patches.push(fromText);
    }

    if (!latest.text && latest.patches.length === 0) {
      throw new Error("Timed out waiting for response from Gemini web UI");
    }

    return {
      ok: true,
      conversation_url: page.url(),
      text: latest.text,
      patches: latest.patches,
    };
  } finally {
    await browser.disconnect();
  }
}

async function main() {
  try {
    const raw = await readStdin();
    if (!raw) {
      throw new Error("Empty BridgeRequest on stdin");
    }
    const req = JSON.parse(raw);
    const res = await runBridge(req);
    process.stdout.write(`${JSON.stringify(res)}\n`);
  } catch (err) {
    process.stdout.write(
      `${JSON.stringify({
        ok: false,
        text: "",
        patches: [],
        error: err instanceof Error ? err.message : String(err),
      })}\n`,
    );
    process.exitCode = 1;
  }
}

main();
