import math, ipaddress
from collections import Counter
from urllib.parse import urlparse
import tldextract

_ext = tldextract.TLDExtract(suffix_list_urls=())  # offline, uses bundled list

def extract_features(url: str) -> dict:
    parsed = urlparse(url)
    host = parsed.hostname or ''
    e = _ext(url)
    try:
        ipaddress.ip_address(host); is_ip = 1
    except ValueError:
        is_ip = 0
    dom = host if is_ip else (f"{e.domain}.{e.suffix}" if e.suffix else e.domain)
    tld = '' if is_ip else e.suffix
    sub = '' if is_ip else e.subdomain
    n = len(url)
    letters = sum(c.isalpha() for c in url)
    digits = sum(c.isdigit() for c in url)
    special = n - letters - digits
    counts = Counter(url)
    entropy = -sum((c/n)*math.log2(c/n) for c in counts.values()) if n else 0.0
    return {
        'url_len': n, 'dom_len': len(dom), 'is_ip': is_ip, 'tld_len': len(tld),
        'subdom_cnt': len(sub.split('.')) if sub else 0,
        'letter_cnt': letters, 'digit_cnt': digits, 'special_cnt': special,
        'eq_cnt': url.count('='), 'qm_cnt': url.count('?'), 'amp_cnt': url.count('&'),
        'dot_cnt': url.count('.'), 'dash_cnt': url.count('-'), 'under_cnt': url.count('_'),
        'letter_ratio': letters/n if n else 0, 'digit_ratio': digits/n if n else 0,
        'spec_ratio': special/n if n else 0,
        'is_https': 1 if parsed.scheme == 'https' else 0,
        'slash_cnt': url.count('/'), 'entropy': entropy,
        'path_len': len(parsed.path), 'query_len': len(parsed.query),
    }
