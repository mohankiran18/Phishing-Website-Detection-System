import test from "node:test";
import assert from "node:assert/strict";
import { actionForPrediction, isTrustedDomain, makeWarningUrl, overrideMatches, shouldSkipNavigation } from "../browser-extension/logic.mjs";
test("only sufficiently risky phishing predictions warn",()=>{assert.equal(actionForPrediction({prediction:"phishing",risk_score:40}),"warn");assert.equal(actionForPrediction({prediction:"phishing",risk_score:15,risk_level:"guarded",decision_score:.5}),"allow");assert.equal(actionForPrediction({prediction:"phishing",risk_score:0,risk_level:"low",decision_score:10}),"allow");assert.equal(actionForPrediction({prediction:"legitimate",risk_score:90}),"allow");assert.equal(actionForPrediction(null),"allow")});
test("trusted domains include subdomains but not suffix lookalikes",()=>{assert.equal(isTrustedDomain("web.whatsapp.com"),true);assert.equal(isTrustedDomain("google.com.evil.test"),false);assert.equal(actionForPrediction({prediction:"phishing",risk_score:90},"https://internet.lpu.in/path"),"allow")});
test("elevated phishing examples from the training CSV still warn",()=>{const risk={prediction:"phishing",risk_score:40,risk_level:"elevated",decision_score:4.35};assert.equal(actionForPrediction(risk,"https://nobell.it/login"),"warn");assert.equal(actionForPrediction(risk,"https://serviciosbys.com/paypal"),"warn")});
test("navigation skips internal and non-web URLs",()=>{assert.equal(shouldSkipNavigation("chrome://settings/","chrome-extension://abc"),true);assert.equal(shouldSkipNavigation("chrome-extension://abc/warning.html","chrome-extension://abc"),true);assert.equal(shouldSkipNavigation("https://example.com/","chrome-extension://abc"),false)});
test("warning page URL does not expose destination",()=>{const u=new URL(makeWarningUrl("chrome-extension://abc/",{prediction:"phishing",risk_score:40}));assert.equal(u.searchParams.get("url"),null);assert.equal(u.searchParams.get("risk"),"40")});
test("override is URL-specific and expires",()=>{assert.equal(overrideMatches({url:"https://a.test/",expires_at:100},"https://a.test/",99),true);assert.equal(overrideMatches({url:"https://b.test/",expires_at:100},"https://a.test/",99),false);assert.equal(overrideMatches({url:"https://a.test/",expires_at:100},"https://a.test/",100),false)});



