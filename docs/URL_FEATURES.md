# URL feature definitions

The extractor in src/url_features.py operates only on the supplied string. It performs no DNS lookup, HTTP request, redirect following, or resource fetch. Values are emitted in a fixed feature order as float32 for the model transformer. The definitions describe syntax in the supplied string; they do not establish whether a host is malicious.

| Feature | Calculation | Rationale | Limitation |
|---|---|---|---|
| url_length | Number of code points in the original string. | Long URLs can expose additional obfuscation or nested destination text. | Long legitimate routes and tracking links are common. |
| hostname_length | Length of the parser's hostname, excluding user-info and port. | An unusually long host may be harder to inspect. | Long legitimate hostnames exist; Unicode code points differ from encoded byte length. |
| path_length | Number of characters in the parsed path. | Captures URL structure after the authority. | Long application routes are normal; malformed inputs yield zero. |
| query_length | Number of characters in the parsed query, excluding ?. | Query payload length can help distinguish compact navigation from parameter-heavy strings. | Legitimate tracking and search URLs can be long. |
| dot_count | Literal periods in the complete original string. | Gives a cheap count of separators and dot-based obfuscation. | Counts periods in paths, queries, and user-info as well as hosts. |
| hyphen_count | Literal hyphens in the complete original string. | Hyphenated hosts and path tokens can be useful structural signals. | Hyphens are common in legitimate naming. |
| digit_count | Unicode digit characters in the complete original string. | Captures numeric hosts, identifiers, and encoded-looking paths. | Numeric IDs and ordinary parameters are common. |
| special_character_count | Characters for which Python str.isalnum() is false in the original string, including punctuation and whitespace. | Measures punctuation density without discarding URL syntax. | Whitespace in malformed strings is counted; this is not a maliciousness score. |
| subdomain_count_approx | For a non-IP host, max(0, hostname-label-count minus 2). A leading www label counts as a subdomain. | Exposes host nesting that can hide the apparent brand in long authorities. | Deliberately uses a two-label suffix approximation, not a Public Suffix List; results can be wrong for suffixes such as co.uk. |
| is_https | 1 only when the parsed scheme is HTTPS, otherwise 0. | Records transport scheme as context. | HTTPS is not evidence that the destination is legitimate or safe. |
| host_is_ip_literal | 1 when ipaddress recognizes the parsed hostname as IPv4 or IPv6. | IP-literal destinations can merit closer inspection. | Some legitimate services use IP literals; malformed hosts return 0. |
| has_at_symbol | 1 if @ appears anywhere in the original string. | @ can separate user-info from the authority and confuse visual inspection. | The character can also appear in paths or queries. |
| query_parameter_count | Number of fields from parse_qsl with blank values retained; a query with a=b&c= counts as two. If parser field limits are exceeded, count ampersands plus one. | Captures parameterized redirects and payloads. | Parameter syntax varies; semicolons are not treated as separators. |
| is_known_shortener | 1 when host equals or is a subdomain of an entry in DEFAULT_SHORTENER_DOMAINS. The list can be replaced through the extractor argument. | Shortened links obscure the final destination in the visible URL. | The list is finite and time-sensitive; use is not proof of phishing. |
| suspicious_pattern_count | Count token-bounded matches for login, log-in, sign-in, signin, verify, account, secure, update, password, banking, confirm, wallet, credential, invoice, and webscr. It checks both raw and once-percent-decoded text and uses the larger count to avoid double counting. | Captures explicit credential or account-action language in URLs. | These terms occur on legitimate sites and attackers can avoid them. |
| character_entropy | Shannon entropy in bits over Unicode code points of the original string: -sum(p log2 p). Empty input returns 0. | Summarizes character diversity that can reflect random-looking tokens. | High entropy also occurs in legitimate IDs and encoded values; it ignores character order. |

Host and component parsing uses urllib.parse.urlsplit. Inputs without a scheme are parsed as authority-style host/path strings. Parser errors produce empty host/path/query components while whole-string counts remain available. The original URL text is never rewritten by feature extraction.
