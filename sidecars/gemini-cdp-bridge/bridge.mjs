#!/usr/bin/env node
/**
 * gamb-gemini-cdp-bridge — SidecarKind::CdpBrowser stdio worker.
 *
 * Reads a single JSON-line BridgeRequest on stdin, attaches to an already-running
 * Chromium instance over CDP (--remote-debugging-port=9222), sends the prompt to
 * gemini.google.com, waits for generation to stabilize, and prints a single
 * JSON-line BridgeResponse on stdout.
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
      for (const sel of patchCodeBlocks) {
        const codeEls = Array.from(last.querySelectorAll(sel));
        for (const codeEl of codeEls) {
          const raw = (codeEl.innerText || "").replace(/\r\n/g, "\n");
          if (raw.includes("diff --git ") || (raw.includes("--- a/") && raw.includes("+++ b/"))) {
            patches.push(raw.endsWith("\n") ? raw : `${raw}\n`);
          }
        }
        if (patches.length > 0) break;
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
    const targetUrl = req.conversation_url || req.target_url;
    const pages = await browser.pages();
    let page = pages.find((p) => p.url().startsWith("https://gemini.google.com"));
    if (!page) {
      page = await browser.newPage();
    }

    if (page.url() !== targetUrl) {
      await page.goto(targetUrl, { waitUntil: "domcontentloaded", timeout: 45000 });
    }

    const { handle: composer } = await findFirst(page, selectors.composer, 20000);
    const before = await readLatestResponse(page, selectors);

    await insertPrompt(page, composer, req.prompt);
    await new Promise((r) => setTimeout(r, 300));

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
      await new Promise((r) => setTimeout(r, 1000));
      const generating = await isAnyVisible(page, selectors.stopButton);
      latest = await readLatestResponse(page, selectors);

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
