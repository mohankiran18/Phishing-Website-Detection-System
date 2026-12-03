const params = new URLSearchParams(window.location.search);
document.getElementById("risk-score").textContent = params.get("risk") ? `${params.get("risk")}/100` : "Unavailable";
document.getElementById("risk-level").textContent = params.get("level") || "Unavailable";
let targetUrl = "Unknown destination";
const pending = await chrome.runtime.sendMessage({ type: "get-pending-warning" });
if (pending?.url) {
  targetUrl = pending.url;
  document.getElementById("target-url").textContent = targetUrl;
  analyze(pending);
} else document.getElementById("ai-state").textContent = "Analysis unavailable because this warning has expired.";
async function analyze(warning) {
  const state = document.getElementById("ai-state");
  try {
    const saved = await chrome.storage.local.get("apiBase");
    const apiBase = String(saved.apiBase || "http://127.0.0.1:8000").replace(/\/+$/, "");
    const result = warning.result || {};
    const response = await fetch(`${apiBase}/api/explain`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: warning.url, prediction: "phishing", risk_score: result.risk_score, risk_level: result.risk_level || params.get("level") || "unknown", decision_score: result.decision_score ?? null }), signal: AbortSignal.timeout(7000) });
    if (!response.ok) throw new Error();
    const data = await response.json(); state.textContent = data.source === "gemini" ? "Gemini generated this URL-only analysis." : "Rule-based explanation (Gemini is unavailable).";
    document.getElementById("ai-summary").textContent = data.explanation || "";
    document.getElementById("ai-bullets").replaceChildren(...(data.bullets || []).map(text => { const li = document.createElement("li"); li.textContent = text; return li; }));
  } catch { state.textContent = "AI explanation is unavailable. Verify the address independently."; }
}
document.getElementById("back").addEventListener("click", () => chrome.runtime.sendMessage({ type: "go-back" }));
document.getElementById("continue").addEventListener("click", async event => {
  const button = event.currentTarget; button.disabled = true;
  const result = await chrome.runtime.sendMessage({ type: "override-once", url: targetUrl });
  if (!result?.ok) { button.disabled = false; button.textContent = "Override expired; scan again"; }
});
