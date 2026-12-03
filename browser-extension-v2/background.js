import { actionForPrediction, makeWarningUrl, overrideMatches, shouldSkipNavigation } from "./logic.mjs";

const DEFAULT_API_BASE = "http://127.0.0.1:8000";
const ownOrigin = new URL(chrome.runtime.getURL("/")).origin;
const pendingKey = id => `pending-warning-${id}`;
const allowKey = id => `allow-once-${id}`;
async function getApiBase() {
  const stored = await chrome.storage.local.get("apiBase");
  return String(stored.apiBase || DEFAULT_API_BASE).replace(/\/+$/, "");
}

chrome.webNavigation.onBeforeNavigate.addListener(async event => {
  if (event.frameId !== 0) return;
  const apiBase = await getApiBase();
  if (shouldSkipNavigation(event.url, ownOrigin, apiBase)) return;
  const allowanceKey = allowKey(event.tabId), stored = await chrome.storage.session.get(allowanceKey), allowance = stored[allowanceKey];
  if (overrideMatches(allowance, event.url)) { await chrome.storage.session.remove(allowanceKey); return; }
  if (allowance) await chrome.storage.session.remove(allowanceKey);
  const controller = new AbortController(), timeout = setTimeout(() => controller.abort(), 4000);
  try {
    const response = await fetch(`${apiBase}/api/predict`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: event.url }), cache: "no-store", signal: controller.signal });
    if (!response.ok) return;
    const result = await response.json();
    if (actionForPrediction(result, event.url, apiBase) !== "warn") return;
    await chrome.storage.session.set({ [pendingKey(event.tabId)]: { url: event.url, expires_at: Date.now() + 120000, result } });
    await chrome.tabs.update(event.tabId, { url: makeWarningUrl(chrome.runtime.getURL("/"), result) });
  } catch { console.warn("Signal Shield backend unavailable; navigation was left unchanged."); }
  finally { clearTimeout(timeout); }
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  const tabId = sender.tab?.id;
  if (!Number.isInteger(tabId)) return false;
  (async () => {
    if (message?.type === "get-pending-warning") {
      const item = (await chrome.storage.session.get(pendingKey(tabId)))[pendingKey(tabId)];
      sendResponse(item && item.expires_at > Date.now() ? { ok: true, url: item.url, result: item.result } : { ok: false }); return;
    }
    if (message?.type === "get-api-base") { sendResponse({ apiBase: await getApiBase() }); return; }
    if (message?.type === "go-back") { await chrome.tabs.update(tabId, { url: "chrome://newtab/" }); sendResponse({ ok: true }); return; }
    if (message?.type === "override-once" && typeof message.url === "string") {
      const key = pendingKey(tabId), item = (await chrome.storage.session.get(key))[key];
      if (!item || item.url !== message.url || item.expires_at <= Date.now()) { sendResponse({ ok: false }); return; }
      await chrome.storage.session.set({ [allowKey(tabId)]: { url: item.url, expires_at: Date.now() + 60000 } });
      await chrome.storage.session.remove(key); await chrome.tabs.update(tabId, { url: item.url }); sendResponse({ ok: true }); return;
    }
    sendResponse({ ok: false });
  })().catch(() => sendResponse({ ok: false }));
  return true;
});
