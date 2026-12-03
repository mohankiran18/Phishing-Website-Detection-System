const DEFAULT_API_BASE = "http://127.0.0.1:8000";
const $ = id => document.getElementById(id);
const trimBase = value => value.trim().replace(/\/+$/, "");
async function apiBase() { const item = await chrome.storage.local.get("apiBase"); return trimBase(item.apiBase || DEFAULT_API_BASE); }
async function testBackend() {
  const base = await apiBase();
  try {
    const response = await fetch(`${base}/api/health`, { cache: "no-store", signal: AbortSignal.timeout(5000) });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const health = await response.json(), pill = $("status");
    if (!health.model_loaded) throw new Error("Model is not loaded");
    pill.textContent = health.gemini_configured ? "Connected • Hybrid + Gemini" : "Connected • Heuristic Fallback";
    pill.className = "pill ok";
    return true;
  } catch { $("status").textContent = "Offline — Check Backend URL"; $("status").className = "pill bad"; return false; }
}
$("apiBase").value = await apiBase();
await testBackend();
$("save").addEventListener("click", async () => {
  const base = trimBase($("apiBase").value);
  try { const parsed = new URL(base); if (!["http:", "https:"].includes(parsed.protocol)) throw new Error(); }
  catch { $("error").textContent = "Enter a valid http:// or https:// backend URL."; return; }
  await chrome.storage.local.set({ apiBase: base }); $("apiBase").value = base; $("error").textContent = ""; await testBackend();
});
$("scan").addEventListener("click", async () => {
  const button = $("scan"); button.disabled = true; $("error").textContent = ""; $("result").hidden = true;
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.url || !/^https?:/i.test(tab.url)) throw new Error("The active tab is not an HTTP or HTTPS page.");
    const base = await apiBase(), response = await fetch(`${base}/api/predict`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ url: tab.url }), signal: AbortSignal.timeout(8000) });
    if (!response.ok) throw new Error(`Scan failed (HTTP ${response.status}).`);
    const scan = await response.json();
    const explainResponse = await fetch(`${base}/api/explain`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ url: tab.url, prediction: scan.prediction, risk_score: scan.risk_score, risk_level: scan.risk_level, decision_score: scan.decision_score }), signal: AbortSignal.timeout(7000) });
    const explanation = explainResponse.ok ? await explainResponse.json() : null;
    $("prediction").textContent = scan.prediction; $("score").textContent = `Risk ${scan.risk_score}/100 · ${scan.risk_level}`;
    $("summary").textContent = explanation?.explanation || scan.explanation || "No explanation available.";
    $("bullets").replaceChildren(...(explanation?.bullets || []).map(item => { const li = document.createElement("li"); li.textContent = item; return li; })); $("result").hidden = false;
  } catch (error) { $("error").textContent = error.message || "Could not scan this tab."; }
  finally { button.disabled = false; }
});
