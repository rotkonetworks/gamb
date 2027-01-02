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

// Scroll chat history containers down to the bottom (background-safe, never
// calls bringToFront) so Angular's infinite-scroller mounts and lays out
// approval cards and the latest model response below tall prompts.
async function scrollChatToBottom(page) {
  try {
    await page.evaluate(() => {
      const explicit = Array.from(
        document.querySelectorAll(
          'infinite-scroller, .chat-history, [data-test-id="chat-history-container"]',
        ),
      );
      const overflow = Array.from(document.querySelectorAll("*")).filter((el) => {
        if (el.clientHeight < 200 || el.isContentEditable) return false;
        if (el.closest?.('[contenteditable="true"]')) return false;
        const s = getComputedStyle(el);
        return (
          (s.overflowY === "auto" || s.overflowY === "scroll") &&
          el.scrollHeight > el.clientHeight + 50
        );
      });
      const seen = new Set();
      for (const el of [...explicit, ...overflow]) {
        if (seen.has(el)) continue;
        seen.add(el);
        if (el.scrollHeight > el.clientHeight) {
          el.scrollTop = el.scrollHeight;
        }
      }
      const responses = document.querySelectorAll("model-response");
      if (responses.length > 0) {
        responses[responses.length - 1].scrollIntoView({
          block: "end",
          inline: "nearest",
        });
      }
    });
  } catch {
    // Page navigating / closed — caller polls again.
  }
}

/**
 * Dismiss a consent/approval dialog on `page`, clicking only positive
 * allow/confirm buttons (never "Don't allow" / Deny / Block / Cancel).
 *
 * Scrolls chat containers to the bottom first so off-screen approval cards
 * below tall prompts are mounted, searches open shadow roots as well as
 * light DOM in reverse document order (newest card first), and scrolls the
 * matched button into view before clicking. Returns true when a button was
 * clicked.
 */
async function dismissConsent(page, selectors) {
  const allowTexts = selectors.consentAllowTexts || [];
  const dismissTexts = selectors.consentDismissTexts || [];
  try {
    await scrollChatToBottom(page);
    return await page.evaluate(
      ({ allowTexts, dismissTexts, negative, allowSelectors, dismissSelectors }) => {
        const isVisible = (el) => {
          if (el.disabled || el.getAttribute("aria-disabled") === "true") return false;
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
        // Match whole trimmed labels or exact word-bounded short phrases so
        // "OK" never hits "Notebook" and "Run" never hits "Truncate".
        const matchesPhrase = (label, needle) => {
          const norm = label.replace(/\s+/g, " ").trim().toLowerCase();
          if (norm === needle) return true;
          if (needle.length <= 3) return false;
          const escaped = needle.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
          return new RegExp(`(^|\\s)${escaped}(\\s|$)`, "i").test(norm);
        };
        const collectAll = (root, selector) => {
          const out = [];
          const walk = (node) => {
            if (!node || !node.querySelectorAll) return;
            for (const el of node.querySelectorAll(selector)) {
              out.push(el);
            }
            for (const el of node.querySelectorAll("*")) {
              if (el.shadowRoot) {
                walk(el.shadowRoot);
              }
            }
          };
          walk(root);
          return out;
        };
        const clickMatch = (hit) => {
          hit.scrollIntoView({ block: "center", inline: "nearest" });
          hit.click();
          return true;
        };
        // 1) Positive text match on a visible button, most specific first,
        //    searching bottom-to-top so the newest approval card wins.
        //    Negative labels are rejected first, so "Don't allow" never wins.
        const candidates = collectAll(
          document,
          "button, [role='button'], input[type='button'], input[type='submit']",
        )
          .filter(isVisible)
          .reverse();
        for (const phrase of [...allowTexts, ...dismissTexts]) {
          const needle = phrase.toLowerCase();
          const hit = candidates.find((el) => {
            const label = labelOf(el).toLowerCase();
            if (!matchesPhrase(label, needle)) return false;
            return !negative.some((n) => label.includes(n));
          });
          if (hit) return clickMatch(hit);
        }
        // 2) CSS selector fallback (also bottom-to-top, guarded against negative labels).
        for (const sel of [...allowSelectors, ...dismissSelectors]) {
          const hits = collectAll(document, sel).filter(isVisible).reverse();
          for (const el of hits) {
            if (negative.some((n) => labelOf(el).toLowerCase().includes(n))) continue;
            return clickMatch(el);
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

async function clearComposer(page, composerHandle) {
  await page.evaluate((el) => {
    el.focus();
    if (el.tagName === "TEXTAREA" || el.tagName === "INPUT") {
      el.value = "";
      el.dispatchEvent(new Event("input", { bubbles: true }));
      return;
    }
    const existingLen = (el.textContent || "").length;
    if (existingLen === 0) return;
    if (existingLen <= 2048) {
      const sel = window.getSelection();
      if (sel) {
        const range = document.createRange();
        range.selectNodeContents(el);
        sel.removeAllRanges();
        sel.addRange(range);
        document.execCommand("delete", false);
      }
    }
    if ((el.textContent || "").length > 0) {
      if (typeof el.replaceChildren === "function") {
        el.replaceChildren();
      } else {
        el.textContent = "";
      }
      el.dispatchEvent(
        new InputEvent("input", { bubbles: true, inputType: "deleteContentBackward" }),
      );
    }
  }, composerHandle);
}

async function insertPrompt(page, composerHandle, prompt) {
  // Always wipe any persisted draft from earlier tabs/sessions first so
  // inserting a new prompt never concatenates onto stale text.
  await clearComposer(page, composerHandle);
  // Use execCommand('insertText') for modest prompts so Angular/Quill updates
  // cleanly; fall back to O(1) textContent + InputEvent for large prompts so
  // Quill never stalls the shared renderer thread.
  await page.evaluate(
    (el, text) => {
      el.focus();
      if (el.tagName === "TEXTAREA" || el.tagName === "INPUT") {
        el.value = text;
        el.dispatchEvent(new Event("input", { bubbles: true }));
        return true;
      }
      const ok = text.length <= 8192 ? document.execCommand("insertText", false, text) : false;
      if (!ok) {
        el.textContent = text;
        el.dispatchEvent(new InputEvent("input", { bubbles: true, data: text }));
      }
      return true;
    },
    composerHandle,
    prompt,
  );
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
    protocolTimeout: 60000,
  });

  let createdPage = null;
  let activePage = null;
  let activeComposer = null;
  let promptSubmitted = false;
  try {
    // `auto_allow` (BridgeRequest field, default true) gates consent-modal
    // auto-approval. Only ever set to `false` explicitly.
    const autoAllow = req.auto_allow !== false;
    const targetUrl = req.conversation_url || req.target_url;
    let page = null;
    if (req.new_tab === true) {
      // Open a dedicated background tab via CDP (never launches a window or
      // brings a tab to the front) so parallel swarm workers stay isolated.
      const cdp = await browser.target().createCDPSession();
      const { targetId } = await cdp.send("Target.createTarget", {
        url: "about:blank",
        background: true,
      });
      await cdp.detach().catch(() => {});
      const target = await browser
        .waitForTarget((t) => t._targetId === targetId, { timeout: 15000 })
        .catch(async () => {
          const targets = browser.targets();
          return targets.find((t) => t._targetId === targetId) || null;
        });
      if (!target) {
        throw new Error(`Timed out attaching to background CDP target ${targetId}`);
      }
      page = await target.page();
      if (!page) {
        throw new Error(`Background CDP target ${targetId} did not expose a Page`);
      }
      createdPage = page;
    } else {
      // Reuse an existing page only (never launch/open a window). Prefer a
      // gemini.google.com page; otherwise reuse the first existing page.
      page = (await browser.pages()).find((p) => p.url().startsWith("https://gemini.google.com"));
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
    activePage = page;
    activeComposer = composer;
    const before = await readLatestResponse(page, selectors);

    await insertPrompt(page, composer, req.prompt);
    await new Promise((r) => setTimeout(r, 300));
    await dismissConsent(page, selectors);

    // Prefer clicking the send button via DOM click (Puppeteer's handle.click()
    // hangs waiting for a compositor frame on background tabs).
    const sendBtn = await findFirst(page, selectors.sendButton, 4000).catch(() => null);
    if (sendBtn) {
      await page.evaluate((el) => el.click(), sendBtn.handle);
    } else if (req.new_tab === true) {
      await page.evaluate((el) => {
        el.focus();
        el.dispatchEvent(
          new KeyboardEvent("keydown", {
            key: "Enter",
            code: "Enter",
            keyCode: 13,
            which: 13,
            bubbles: true,
            cancelable: true,
          }),
        );
      }, composer);
    } else {
      await page.keyboard.press("Enter");
    }

    // Fail fast if the prompt never actually sent instead of waiting out the
    // full turn timeout and leaving an unsent draft persisted in Gemini.
    const sendCheckDeadline = Date.now() + 8000;
    while (Date.now() < sendCheckDeadline) {
      const remainingLen = await page
        .evaluate(
          (el) => (el.tagName === "TEXTAREA" || el.tagName === "INPUT" ? el.value : el.innerText || "").trim().length,
          composer,
        )
        .catch(() => 0);
      const generatingNow = await isAnyVisible(page, selectors.stopButton);
      const cur = await readLatestResponse(page, selectors).catch(() => before);
      if (remainingLen === 0 || generatingNow || cur.count > before.count || cur.text !== before.text) {
        promptSubmitted = true;
        break;
      }
      await new Promise((r) => setTimeout(r, 400));
    }
    if (!promptSubmitted) {
      const remainingLen = await page
        .evaluate(
          (el) => (el.tagName === "TEXTAREA" || el.tagName === "INPUT" ? el.value : el.innerText || "").trim().length,
          composer,
        )
        .catch(() => -1);
      const sendDisabled = sendBtn
        ? await page
            .evaluate((el) => Boolean(el.disabled || el.getAttribute("aria-disabled") === "true"), sendBtn.handle)
            .catch(() => null)
        : "missing";
      await clearComposer(page, composer).catch(() => {});
      throw new Error(
        `Prompt was not submitted (composer still has ${remainingLen} chars; send button disabled=${sendDisabled})`,
      );
    }

    await scrollChatToBottom(page);

    const timeoutMs = Math.max(15000, (req.timeout_secs || 300) * 1000);
    const deadline = Date.now() + timeoutMs;
    let lastText = "";
    let stableTicks = 0;
    let consentGraceUntil = 0;
    let latest = { count: before.count, text: "", patches: [] };

    const isConsentCardText = (t) =>
      /are you sure you want to proceed with this action/i.test(t || "") &&
      /\bdon't allow\b/i.test(t || "") &&
      /\ballow\b/i.test(t || "");

    while (Date.now() < deadline) {
      // Keep chat scrolled down so off-screen approval cards and newly
      // streamed responses stay mounted and visible inside the scroller.
      await scrollChatToBottom(page);
      // Re-run consent dismissal between every poll (500ms) — a modal can
      // appear mid-generation and freeze the response in an existing node.
      const clickedConsent = await dismissConsentLoop(page, selectors, autoAllow);
      if (clickedConsent) {
        // Give Gemini time to resume generation after an Allow click so we
        // never return the approval card itself as the final answer.
        consentGraceUntil = Date.now() + 12000;
        stableTicks = 0;
        lastText = "";
      }
      const generating = await isAnyVisible(page, selectors.stopButton);
      latest = await readLatestResponse(page, selectors);

      // Text change also counts as a new response: a consent-interrupted
      // answer renders into an existing node, so count may not increase.
      const hasNewResponse =
        latest.count > before.count || (latest.text.length > 0 && latest.text !== before.text);

      // Never treat an un-resumed consent card as a completed response.
      const waitingAfterConsent = Date.now() < consentGraceUntil || isConsentCardText(latest.text);

      if (hasNewResponse && !generating && !waitingAfterConsent) {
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

    // Final sweep: scroll down, one last consent dismissal, re-read everything
    // (ALL `pre code` blocks in the last response), then fall back to scanning
    // the raw `text` for a ```diff / ```patch fence or a bare `diff --git`
    // so `patches` is populated even when the diff is plain markdown text.
    await scrollChatToBottom(page);
    await dismissConsent(page, selectors);
    await scrollChatToBottom(page);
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
    if (!promptSubmitted && activeComposer && activePage) {
      await clearComposer(activePage, activeComposer).catch(() => {});
    }
    if (createdPage && req.close_tab !== false) {
      await createdPage.close().catch(() => {});
    }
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
