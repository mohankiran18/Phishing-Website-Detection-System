from backend.app.services.history import sanitized_url_display

def test_history_redacts_userinfo_path_query_and_fragment():
    display=sanitized_url_display("https://user:password@example.test/private/path?token=abc#frag")
    assert display=="https://example.test/[path and query omitted]"
    assert all(secret not in display for secret in ("password","private","token","abc","frag"))
