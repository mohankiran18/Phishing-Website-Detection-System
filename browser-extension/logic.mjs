const TRUSTED_DOMAINS = Object.freeze([
  "google.com", "whatsapp.com", "instagram.com", "lpu.in", "github.com",
  "localhost", "127.0.0.1"
]);

export function isTrustedDomain(hostname) {
  const host = String(hostname ?? "").toLowerCase().replace(/\.$/, "");
  return TRUSTED_DOMAINS.some(domain => host === domain || host.endsWith(`.${domain}`));
}

export function actionForPrediction(payload, rawUrl = "") {
  if (payload?.prediction !== "phishing") return "allow";
  try {
    if (isTrustedDomain(new URL(rawUrl).hostname)) return "allow";
  } catch { /* URL validation is handled by the caller/API. */ }
  const score = Number(payload?.risk_score);
  const level = String(payload?.risk_level ?? payload?.level ?? "").toLowerCase();
  const margin = Number(payload?.decision_score);
  if (level === "low" || (Number.isFinite(score) && score < 15)) return "allow";
  return (Number.isFinite(score) && score >= 35) ||
    ["elevated", "high"].includes(level) ||
    (Number.isFinite(margin) && margin >= 1) ? "warn" : "allow";
}
export function shouldSkipNavigation(rawUrl, extensionOrigin) {
  try {
    const parsed = new URL(rawUrl);
    if (extensionOrigin && parsed.origin === extensionOrigin) return true;
    return !["http:", "https:"].includes(parsed.protocol);
  } catch { return true; }
}
export function makeWarningUrl(base, prediction) {
  const warning = new URL("warning.html", base);
  warning.searchParams.set("risk", String(prediction?.risk_score ?? ""));
  warning.searchParams.set("level", String(prediction?.risk_level ?? "unknown"));
  return warning.toString();
}
export function overrideMatches(allowance, pendingUrl, now = Date.now()) {
  return Boolean(allowance && allowance.url === pendingUrl && Number(allowance.expires_at) > now);
}
