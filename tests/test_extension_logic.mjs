import test from "node:test";
import assert from "node:assert/strict";
import { actionForPrediction, makeWarningUrl, overrideMatches, shouldSkipNavigation } from "../browser-extension/logic.mjs";
test("only phishing predictions warn",()=>{assert.equal(actionForPrediction({prediction:"phishing"}),"warn");assert.equal(actionForPrediction({prediction:"legitimate"}),"allow");assert.equal(actionForPrediction(null),"allow")});
test("navigation skips internal and non-web URLs",()=>{assert.equal(shouldSkipNavigation("chrome://settings/","chrome-extension://abc"),true);assert.equal(shouldSkipNavigation("chrome-extension://abc/warning.html","chrome-extension://abc"),true);assert.equal(shouldSkipNavigation("https://example.com/","chrome-extension://abc"),false)});
test("warning page URL does not expose destination",()=>{const u=new URL(makeWarningUrl("chrome-extension://abc/",{prediction:"phishing",risk_score:40}));assert.equal(u.searchParams.get("url"),null);assert.equal(u.searchParams.get("risk"),"40")});
test("override is URL-specific and expires",()=>{assert.equal(overrideMatches({url:"https://a.test/",expires_at:100},"https://a.test/",99),true);assert.equal(overrideMatches({url:"https://b.test/",expires_at:100},"https://a.test/",99),false);assert.equal(overrideMatches({url:"https://a.test/",expires_at:100},"https://a.test/",100),false)});



