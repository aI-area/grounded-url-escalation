"""CPU preprocessing for two TensorFlow baselines.

1. StealthPhisher: the 23 URL-string features of its extractor for the corpus
   training split, every source row and every test row. Its 5 page-content
   features (IsUnreachable, LineOfCode, LongestLineLength, HasTitle,
   HasFavicon) require fetching the page and are dropped; no page is fetched.
2. GramBeddings: effective second-level-domain groups of every source row for
   the authors' domain-stratified validation split.
"""
import argparse
import ipaddress
import os
import sys
from multiprocessing import Pool
from urllib.parse import urlparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

PAGE_FEATURES = ["IsUnreachable", "LineOfCode", "LongestLineLength", "HasTitle", "HasFavicon"]
_STEALTH_DIR = None


def _no_network(*args, **kwargs):
    raise RuntimeError("network access disabled: URL strings only")


def _init(stealth_dir):
    global EXTRACTOR, KEEP
    import tldextract

    sys.path.insert(0, stealth_dir)
    import stealth_features as sf

    sf.requests.get = _no_network
    sf.tldextract.extract = tldextract.TLDExtract(suffix_list_urls=())
    EXTRACTOR = sf.StealthPhisherExtractor(timeout=0)
    KEEP = [i for i, c in enumerate(EXTRACTOR.feature_columns) if c not in PAGE_FEATURES]


def _chunk(urls):
    return np.asarray([[v[i] for i in KEEP] for v in (EXTRACTOR.process_url(u) for u in urls)], dtype="float32")


def stealth_features(urls, pool):
    chunks = np.array_split(np.asarray(urls, dtype=object), max(1, len(urls) // 20000))
    return np.vstack(pool.map(_chunk, [list(c) for c in chunks]))


def effective_sld(url):
    """GramBeddings' extract_esld: registered domain, or the host for IP addresses."""
    import tldextract

    raw = str(url).strip()
    if not raw:
        return "__EMPTY__"
    try:
        parsed = urlparse(raw if "://" in raw else "//" + raw)
        host = parsed.hostname
        if not host:
            return raw.lower()
        host = host.lower().rstrip(".")
        try:
            ipaddress.ip_address(host)
            return host
        except ValueError:
            pass
        ext = tldextract.TLDExtract(suffix_list_urls=())(host)
        return f"{ext.domain}.{ext.suffix}".lower() if ext.domain and ext.suffix else host
    except Exception:
        return raw.lower()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = common.config(a.config)
    out = cfg.work_dir / "baselines" / "features"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "complete.json").exists():
        return
    stealth_dir = str(common.third_party(cfg) / "StealthPhisher")
    with Pool(a.workers, initializer=_init, initargs=(stealth_dir,)) as pool:
        _init(stealth_dir)
        columns = [c for c in EXTRACTOR.feature_columns if c not in PAGE_FEATURES]
        urls, _, _ = common.corpus(cfg, a.smoke)
        np.save(out / "stealth_corpus.npy", stealth_features(urls, pool))
        for name in cfg.sources + cfg.targets + cfg.held_out:
            df = common.load_dataset(cfg, name)
            np.save(out / f"stealth_{name}.npy", stealth_features(df.url.astype(str).tolist(), pool))
            if name in cfg.sources:
                groups = pool.map(effective_sld, df.url.astype(str).tolist(), chunksize=5000)
                np.save(out / f"esld_{name}.npy", np.asarray(groups, dtype=object), allow_pickle=True)
    common.write_json(out / "complete.json", {"stealth_columns": columns, "dropped_page_features": PAGE_FEATURES,
                                              "smoke": a.smoke})


if __name__ == "__main__":
    main()
