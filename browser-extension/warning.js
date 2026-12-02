const params = new URLSearchParams(window.location.search);
let targetUrl = "Unknown destination";
document.getElementById("risk-score").textContent = params.get("risk") ? `${params.get("risk")}/100` : "Unavailable";
document.getElementById("risk-level").textContent = params.get("level") || "Unavailable";
const pending = await chrome.runtime.sendMessage({ type: "get-pending-warning" });
if (pending?.url) {
  targetUrl = pending.url;
  document.getElementById("target-url").textContent = targetUrl;
}
document.getElementById("back").addEventListener("click", () => chrome.runtime.sendMessage({ type: "go-back" }));
document.getElementById("continue").addEventListener("click", async () => {
  const button = document.getElementById("continue");
  button.disabled = true;
  const result = await chrome.runtime.sendMessage({ type: "override-once", url: targetUrl });
  if (!result?.ok) { button.disabled = false; button.textContent = "Override expired; scan again"; }
});
