# Chromium MV3 warning prototype

1. Start API at `127.0.0.1:8000`.
2. Visit `chrome://extensions`, enable Developer mode, and choose **Load unpacked** for this directory.
3. Copy the extension ID. Add `chrome-extension://<ID>` to `CORS_ORIGINS` in root `.env`, then restart API.
4. For top-frame HTTP(S) navigation, extension sends the URL string to local API. A phishing result redirects to warning. Override is one-time, URL-specific, and expires.

Permissions are `webNavigation`, session storage, tabs, and local API host access. It does not inspect page content, cookies, credentials, or forms. API failure leaves navigation unchanged and logs no URL.

**Timing limitation:** MV3 `webNavigation.onBeforeNavigate` does not suspend the request pending inference. The destination may start loading before warning redirect. This prototype is not a dependable blocking security boundary.
