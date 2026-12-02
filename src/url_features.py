"""Offline, deterministic structural features for untrusted URL strings."""
from __future__ import annotations
from collections import Counter
import ipaddress
import math
import re
from urllib.parse import parse_qsl, unquote, urlsplit
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# A small documented list of known URL shortener hostnames; configurable by callers.
DEFAULT_SHORTENER_DOMAINS = (
    "bit.ly","tinyurl.com","t.co","goo.gl","ow.ly","is.gd","buff.ly",
    "adf.ly","cutt.ly","rebrand.ly","shorturl.at","tiny.cc","lnkd.in","bit.do",
)
# Explicit credential/financial/action terms; count token-like matches, not raw substrings.
DEFAULT_SUSPICIOUS_PATTERNS = (
    "login","log-in","sign-in","signin","verify","account","secure","update",
    "password","banking","confirm","wallet","credential","invoice","webscr",
)
_SUSPICIOUS_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])(?:login|log[-_]in|sign[-_]in|signin|verify|account|secure|update|password|banking|confirm|wallet|credential|invoice|webscr)(?![A-Za-z0-9])"
)
URL_FEATURE_NAMES = (
    "url_length","hostname_length","path_length","query_length","dot_count",
    "hyphen_count","digit_count","special_character_count","subdomain_count_approx",
    "is_https","host_is_ip_literal","has_at_symbol","query_parameter_count",
    "is_known_shortener","suspicious_pattern_count","character_entropy",
)

def _entropy(value: str) -> float:
    if not value:
        return 0.0
    n=len(value)
    return -sum((c/n)*math.log2(c/n) for c in Counter(value).values())

def _parsed_parts(value: str):
    raw=value.strip() if isinstance(value,str) else ""
    try:
        if raw.startswith("//"):
            p=urlsplit(raw)
        elif re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://",raw):
            p=urlsplit(raw)
        else:
            p=urlsplit("//"+raw)
        return p
    except (ValueError, UnicodeError):
        return None

def extract_url_features(url: str, shortener_domains=DEFAULT_SHORTENER_DOMAINS) -> dict[str,float]:
    """Extract named numeric features without DNS, HTTP, or other network access.

    The subdomain feature subtracts only the final two hostname labels; it is an
    approximation and does not use a Public Suffix List.
    """
    raw=url if isinstance(url,str) else ""
    p=_parsed_parts(raw)
    host=(p.hostname or "") if p is not None else ""
    path=p.path if p is not None else ""
    query=p.query if p is not None else ""
    scheme=p.scheme.lower() if p is not None else ""
    try:
        ip_flag=1.0 if host and ipaddress.ip_address(host).version in (4,6) else 0.0
    except ValueError:
        ip_flag=0.0
    host_labels=host.rstrip(".").split(".") if host else []
    subdomains=float(max(0,len(host_labels)-2)) if host and not ip_flag else 0.0
    normalized_shorteners=tuple(d.lower().rstrip(".") for d in shortener_domains)
    shortener=any(host.lower().rstrip(".")==d or host.lower().rstrip(".").endswith("."+d)
                  for d in normalized_shorteners)
    try:
        params=len(parse_qsl(query,keep_blank_values=True,max_num_fields=2048)) if query else 0
    except ValueError:
        # Bound parser work for pathological queries; count separators as a conservative fallback.
        params=query.count("&")+1 if query else 0
    return {
        "url_length":float(len(raw)),
        "hostname_length":float(len(host)),
        "path_length":float(len(path)),
        "query_length":float(len(query)),
        "dot_count":float(raw.count(".")),
        "hyphen_count":float(raw.count("-")),
        "digit_count":float(sum(ch.isdigit() for ch in raw)),
        "special_character_count":float(sum(not ch.isalnum() for ch in raw)),
        "subdomain_count_approx":subdomains,
        "is_https":float(scheme=="https"),
        "host_is_ip_literal":ip_flag,
        "has_at_symbol":float("@" in raw),
        "query_parameter_count":float(params),
        "is_known_shortener":float(shortener),
        "suspicious_pattern_count":float(max(len(_SUSPICIOUS_RE.findall(raw)), len(_SUSPICIOUS_RE.findall(unquote(raw,errors="replace"))))),
        "character_entropy":float(_entropy(raw)),
    }

def extract_feature_array(urls, shortener_domains=DEFAULT_SHORTENER_DOMAINS) -> np.ndarray:
    return np.asarray([[extract_url_features(u,shortener_domains)[name] for name in URL_FEATURE_NAMES]
                       for u in urls],dtype=np.float32)

class URLFeatureTransformer(BaseEstimator,TransformerMixin):
    """scikit-learn adapter; it learns no statistics during fit."""
    def __init__(self, shortener_domains=DEFAULT_SHORTENER_DOMAINS):
        self.shortener_domains=shortener_domains
    def fit(self,X,y=None):
        return self
    def transform(self,X):
        return extract_feature_array(X,self.shortener_domains)
    def get_feature_names_out(self,input_features=None):
        return np.asarray(URL_FEATURE_NAMES,dtype=object)

