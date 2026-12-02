export function actionForPrediction(payload) {
  return payload?.prediction === "phishing" ? "warn" : "allow";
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
