import { actionForPrediction, makeWarningUrl, overrideMatches, shouldSkipNavigation } from "./logic.mjs";

const API_BASE = "http://127.0.0.1:8000";
const ownOrigin = new URL(chrome.runtime.getURL("/")).origin;
const pendingKey = (tabId) => `pending-warning-${tabId}`;
const allowKey = (tabId) => `allow-once-${tabId}`;

chrome.webNavigation.onBeforeNavigate.addListener(async (event) => {
  if (event.frameId !== 0 || shouldSkipNavigation(event.url, ownOrigin)) return;
  const allowanceKey = allowKey(event.tabId);
  const stored = await chrome.storage.session.get(allowanceKey);
  const allowance = stored[allowanceKey];
  if (overrideMatches(allowance, event.url)) {
    await chrome.storage.session.remove(allowanceKey);
    return;
  }
  if (allowance) await chrome.storage.session.remove(allowanceKey);

  try {
    const response = await fetch(`${API_BASE}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: event.url }),
      cache: "no-store"
    });
    if (!response.ok) return;
    const result = await response.json();
    if (actionForPrediction(result, event.url) !== "warn") return;
    const pending = { url: event.url, expires_at: Date.now() + 120000, result };
    await chrome.storage.session.set({ [pendingKey(event.tabId)]: pending });
    await chrome.tabs.update(event.tabId, { url: makeWarningUrl(chrome.runtime.getURL("/"), result) });
  } catch {
    // Fail open: a local API outage never silently blocks or rewrites a navigation.
    console.warn("Local phishing API unavailable; navigation was left unchanged.");
  }
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  const tabId = sender.tab?.id;
  if (!Number.isInteger(tabId)) return false;
  (async () => {
    if (message?.type === "get-pending-warning") {
      const stored = await chrome.storage.session.get(pendingKey(tabId));
      const pending = stored[pendingKey(tabId)];
      if (!pending || pending.expires_at <= Date.now()) { sendResponse({ ok: false }); return; }
      sendResponse({ ok: true, url: pending.url, risk_score: pending.result.risk_score, risk_level: pending.result.risk_level });
      return;
    }
    if (message?.type === "go-back") {
      await chrome.tabs.update(tabId, { url: "chrome://newtab/" });
      sendResponse({ ok: true });
      return;
    }
    if (message?.type === "override-once" && typeof message.url === "string") {
      const key = pendingKey(tabId);
      const stored = await chrome.storage.session.get(key);
      const pending = stored[key];
      if (!pending || pending.url !== message.url || pending.expires_at <= Date.now()) {
        sendResponse({ ok: false });
        return;
      }
      await chrome.storage.session.set({ [allowKey(tabId)]: { url: pending.url, expires_at: Date.now() + 60000 } });
      await chrome.storage.session.remove(key);
      await chrome.tabs.update(tabId, { url: pending.url });
      sendResponse({ ok: true });
      return;
    }
    sendResponse({ ok: false });
  })().catch(() => sendResponse({ ok: false }));
  return true;
});




