import test from "node:test";
import assert from "node:assert/strict";
import { actionForPrediction, configuredApiHost, isTrustedDomain, makeWarningUrl, shouldSkipNavigation } from "../browser-extension-v2/logic.mjs";

test("trusted allowlist matches domain boundaries", () => {
  assert.equal(isTrustedDomain("web.whatsapp.com"), true);
  assert.equal(isTrustedDomain("google.com.evil.test"), false);
});
test("configured API host is skipped and allowed", () => {
  const base = "https://api.example.com/v1";
  assert.equal(configuredApiHost(base), "api.example.com");
  assert.equal(shouldSkipNavigation("https://api.example.com/docs", "chrome-extension://abc", base), true);
  assert.equal(actionForPrediction({ prediction: "phishing", risk_score: 90 }, "https://api.example.com/health", base), "allow");
});
test("risk-band gating warns only for elevated phishing", () => {
  assert.equal(actionForPrediction({ prediction: "phishing", risk_score: 40, risk_level: "elevated" }, "https://bad.test/"), "warn");
  assert.equal(actionForPrediction({ prediction: "phishing", risk_score: 10, risk_level: "low" }, "https://bad.test/"), "allow");
  assert.equal(actionForPrediction({ prediction: "legitimate", risk_score: 90 }, "https://bad.test/"), "allow");
});
test("warning URL carries score without destination", () => {
  const warning = new URL(makeWarningUrl("chrome-extension://abc/", { risk_score: 40, risk_level: "high" }));
  assert.equal(warning.pathname, "/warning.html");
  assert.equal(warning.searchParams.get("risk"), "40");
  assert.equal(warning.searchParams.has("url"), false);
});
