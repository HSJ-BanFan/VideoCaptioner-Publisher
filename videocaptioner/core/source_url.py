"""Public source URL cleanup shared by downloads and publish plans."""

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_PRIVATE_QUERY_KEY = re.compile(
    r"token|secret|password|passwd|cookie|credential|api.?key|csrf|voucher|session|authorization|"
    r"SESSDATA|bili_jct|DedeUserID|phpsessid|jwt|bearer|passphrase|authkey|accesskey|"
    r"(?:^|[-_.])(?:auth|sig|signature|key|pass|pwd)(?:$|[-_.])|^h$",
    re.IGNORECASE,
)
TRACKING_QUERY_KEYS = frozenset({"si", "t", "feature", "fbclid", "gclid"})


def clean_public_url(url: str, *, strip_tracking: bool = False) -> str:
    """Remove userinfo and private query fields without rebuilding host/port syntax."""
    try:
        parts = urlsplit(url.strip())
        netloc_clean = parts.netloc.rsplit("@", 1)[-1]
        if parts.scheme not in ("http", "https") or not netloc_clean or not parts.hostname:
            return ""
    except ValueError:
        return ""
    query = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not _PRIVATE_QUERY_KEY.search(key)
        and not (strip_tracking and (key.lower() in TRACKING_QUERY_KEYS or key.lower().startswith("utm_")))
    ]
    return urlunsplit((parts.scheme, netloc_clean, parts.path, urlencode(query), ""))
