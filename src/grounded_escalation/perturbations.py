"""Label-preserving URL perturbations used for the robustness analysis.

Each function takes a URL, its label and a seeded ``random.Random`` and
returns the perturbed URL. Labels are inherited from the original URL; the
transformations are a controlled stress test, not an adaptive attack.
"""
from __future__ import annotations

import random
from typing import Callable, Dict
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

Perturbation = Callable[[str, int, random.Random], str]
BRANDS = ["paypal", "apple", "microsoft", "amazon", "netflix"]


def split_url(url: str):
    stripped = str(url).strip()
    if "://" not in stripped:
        return stripped, urlsplit("http://" + stripped), False
    return stripped, urlsplit(stripped), True


def restore_url(parsed, had_scheme: bool) -> str:
    out = urlunsplit(parsed)
    if not had_scheme:
        for prefix in ("http://", "https://"):
            if out.startswith(prefix):
                return out[len(prefix):]
    return out


def scheme(url: str, label: int, rng: random.Random) -> str:
    original, parsed, had_scheme = split_url(url)
    if not had_scheme:
        return "https://" + original
    return urlunsplit(parsed._replace(scheme="https" if parsed.scheme.lower() == "http" else "http"))


def trailing_slash(url: str, label: int, rng: random.Random) -> str:
    _, parsed, had_scheme = split_url(url)
    path = parsed.path or ""
    if not path or path == "/":
        path = "/"
    elif path.endswith("/"):
        path = path.rstrip("/")
    else:
        path = path + "/"
    return restore_url(parsed._replace(path=path), had_scheme)


def benign_query(url: str, label: int, rng: random.Random) -> str:
    _, parsed, had_scheme = split_url(url)
    query = parse_qsl(parsed.query, keep_blank_values=True)
    additions = [("utm_source", "newsletter"), ("utm_medium", "email"), ("ref", "home"),
                 ("session", str(rng.randint(100000, 999999))), ("lang", "en")]
    query.append(rng.choice(additions))
    return restore_url(parsed._replace(query=urlencode(query)), had_scheme)


def path_depth(url: str, label: int, rng: random.Random) -> str:
    _, parsed, had_scheme = split_url(url)
    path = parsed.path or "/"
    token = rng.choice(["assets", "static", "content", "login", "verify", "secure"])
    if path.endswith("/"):
        new_path = path + token
    else:
        new_path = "/" + token if path in ("", "/") else path.rstrip("/") + "/" + token
    return restore_url(parsed._replace(path=new_path), had_scheme)


def percent_encoding(url: str, label: int, rng: random.Random) -> str:
    _, parsed, had_scheme = split_url(url)
    chars = list(parsed.path or "/index")
    positions = [i for i, ch in enumerate(chars) if ch.isascii() and ch.isalnum()]
    rng.shuffle(positions)
    for i in positions[: max(1, min(3, len(positions)))]:
        chars[i] = f"%{ord(chars[i]):02X}"
    return restore_url(parsed._replace(path="".join(chars)), had_scheme)


def subdomain_hyphen(url: str, label: int, rng: random.Random) -> str:
    _, parsed, had_scheme = split_url(url)
    host = parsed.netloc
    prefix = ""
    if "@" in host:
        userinfo, host = host.rsplit("@", 1)
        prefix = userinfo + "@"
    suffix = ""
    if ":" in host and not host.startswith("["):
        host, port = host.rsplit(":", 1)
        suffix = ":" + port
    parts = host.split(".")
    if len(parts) >= 3 and len(parts[0]) > 3:
        first = parts[0]
        pos = max(1, min(len(first) - 1, len(first) // 2))
        parts[0] = first[:pos] + "-" + first[pos:]
    elif len(parts) >= 2:
        parts.insert(0, "secure-login")
    else:
        parts[0] = "secure-" + parts[0] if parts and parts[0] else "secure-login"
    return restore_url(parsed._replace(netloc=prefix + ".".join(parts) + suffix), had_scheme)


def delimiter_noise(url: str, label: int, rng: random.Random) -> str:
    _, parsed, had_scheme = split_url(url)
    path = parsed.path or "/"
    if path in ("", "/"):
        path = "/index"
    delim = rng.choice(["-", "_", "."])
    parts = [p for p in path.split("/") if p]
    if parts:
        idx = rng.randrange(len(parts))
        part = parts[idx]
        parts[idx] = part[: len(part) // 2] + delim + part[len(part) // 2:] if len(part) > 2 else part + delim + "id"
        path = "/" + "/".join(parts)
    else:
        path = "/index" + delim + "id"
    return restore_url(parsed._replace(path=path), had_scheme)


def combined(url: str, label: int, rng: random.Random) -> str:
    """Three distinct transformations applied in sequence."""
    transforms = [scheme, benign_query, path_depth, percent_encoding, subdomain_hyphen, delimiter_noise]
    out = url
    for fn in rng.sample(transforms, k=3):
        out = fn(out, label, rng)
    return out


def brand_insertion(url: str, label: int, rng: random.Random) -> str:
    """Prefix the path with a well-known brand name."""
    _, parsed, had_scheme = split_url(url)
    path = parsed.path or "/"
    rest = "/" + path.lstrip("/") if path.strip("/") else "/"
    return restore_url(parsed._replace(path="/" + rng.choice(BRANDS) + rest), had_scheme)


FAMILIES: Dict[str, Perturbation] = {
    "scheme": scheme,
    "trailing_slash": trailing_slash,
    "benign_query": benign_query,
    "path_depth": path_depth,
    "percent_encoding": percent_encoding,
    "subdomain_hyphen": subdomain_hyphen,
    "delimiter_noise": delimiter_noise,
    "combined": combined,
    "brand_insertion": brand_insertion,
}


def perturb(family: str, url: str, label: int, index: int) -> str:
    """Deterministic perturbation of the ``index``-th sampled URL."""
    rng = random.Random(f"{family}-{index}")
    try:
        return FAMILIES[family](url, label, rng)
    except Exception:
        return url
