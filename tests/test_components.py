"""Unit tests for the CPU-side components."""
from types import SimpleNamespace

import numpy as np
import pytest

from grounded_escalation.data import clean_url, match_key
from grounded_escalation.detector import escalation_mask
from grounded_escalation.knowledge import format_evidence, yes_probability
from grounded_escalation.metrics import binary_metrics, paired_comparison
from grounded_escalation.perturbations import FAMILIES, perturb
from grounded_escalation.stacking import combine, fit_stacker, logit


# ---------------------------------------------------------------------- URLs
def test_clean_url_adds_scheme_and_lowercases():
    pytest.importorskip("ftfy")
    assert clean_url("  Example.COM/Login ") == "http://example.com/login"
    assert clean_url("https://a.b/c") == "https://a.b/c"
    assert len(clean_url("x" * 1000)) == 512


def test_match_key_ignores_scheme_www_and_trailing_slash():
    assert match_key("https://www.paypal.com/") == match_key("http://paypal.com")
    assert match_key("paypal.com/a") != match_key("paypal.com/b")


# ---------------------------------------------------------------------- gate and stacking
def test_escalation_mask():
    p = np.array([0.05, 0.1, 0.11, 0.5, 0.89, 0.9, 0.95])
    assert escalation_mask(p, 0.40).tolist() == [False, False, True, True, True, False, False]


def test_stacker_keeps_non_escalated_scores():
    rng = np.random.default_rng(0)
    parts = []
    for _ in range(3):
        y = rng.integers(0, 2, 200)
        p_det = np.clip(0.5 + 0.2 * (y - 0.5) + rng.normal(0, 0.1, 200), 0.11, 0.89)
        p_llm = np.clip(y * 0.8 + 0.1 + rng.normal(0, 0.05, 200), 0.01, 0.99)
        parts.append((p_det, p_llm, y))
    model = fit_stacker(parts)
    assert model.coef_[0][1] > 0
    p_det = np.array([0.02, 0.6, 0.98])
    esc = escalation_mask(p_det, 0.40)
    out = combine(p_det, np.array([0.5, 0.9, 0.5]), esc, model)
    assert out[0] == 0.02 and out[2] == 0.98 and 0 < out[1] < 1


def test_stacker_weights_transfers_equally():
    """Duplicating every row of one transfer leaves the fit essentially unchanged
    (only the strength of the fixed L2 penalty relative to the data changes)."""
    rng = np.random.default_rng(1)
    parts = [(rng.uniform(0.1, 0.9, n), rng.uniform(0.01, 0.99, n), rng.integers(0, 2, n)) for n in (50, 80, 120)]
    a = fit_stacker(parts)
    doubled = [parts[0], parts[1], tuple(np.r_[x, x] for x in parts[2])]
    b = fit_stacker(doubled)
    np.testing.assert_allclose(a.coef_, b.coef_, rtol=2e-2, atol=1e-3)


def test_logit_is_clipped():
    assert np.isfinite(logit(np.array([0.0, 1.0]))).all()


# ---------------------------------------------------------------------- metrics
def test_binary_metrics_perfect_and_inverted():
    y = np.array([0, 0, 1, 1])
    perfect = binary_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert perfect["f1"] == 100 and perfect["fpr"] == 0 and perfect["auc"] == 100 and perfect["r1"] == 100
    inverted = binary_metrics(y, np.array([0.9, 0.8, 0.2, 0.1]))
    assert inverted["f1"] == 0 and inverted["fpr"] == 100


def test_paired_comparison_counts_wins():
    import pandas as pd

    idx = pd.MultiIndex.from_product([["TR-1", "TR-2", "TR-3"], ["TE-1", "TE-2", "TE-3", "TE-4", "TE-5"]],
                                     names=["source", "target"])
    ours = pd.DataFrame({"f1": np.arange(15) + 1.0, "fpr": np.full(15, 2.0)}, index=idx)
    other = pd.DataFrame({"f1": np.arange(15) + 0.5, "fpr": np.full(15, 3.0)}, index=idx)
    res = paired_comparison(ours, other, ["f1", "fpr"], resamples=200)
    assert res["f1"]["wins"] == 15 and res["fpr"]["wins"] == 15
    assert res["f1"]["mean_difference"] == pytest.approx(0.5)


# ---------------------------------------------------------------------- language model inputs
def test_format_evidence_skips_the_query_itself():
    corpus = np.array(["http://paypal.com/", "http://paypa1-login.com/x", "https://www.paypal.com"])
    labels = np.array([0, 1, 0])
    ev = format_evidence("https://paypal.com", [0, 1, 2], [0.97, 0.9, 0.8], corpus, labels, shown=8)
    lines = ev.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("1. http://paypa1-login.com/x") and "phishing (similarity 0.90)" in lines[0]


def test_yes_probability():
    lp = {1: SimpleNamespace(decoded_token="Yes", logprob=np.log(0.6)),
          2: SimpleNamespace(decoded_token=" no", logprob=np.log(0.2)),
          3: SimpleNamespace(decoded_token="Maybe", logprob=np.log(0.2))}
    assert yes_probability(lp) == pytest.approx(0.75)
    assert yes_probability({1: SimpleNamespace(decoded_token="x", logprob=0.0)}) == 0.5


# ---------------------------------------------------------------------- perturbations
@pytest.mark.parametrize("family", list(FAMILIES))
def test_perturbations_are_deterministic(family):
    url = "http://login.secure-bank.example.com/account/verify.php?id=7"
    a, b = perturb(family, url, 1, 3), perturb(family, url, 1, 3)
    assert a == b and isinstance(a, str) and a


def test_scheme_and_brand_insertion():
    assert perturb("scheme", "http://a.com/x", 1, 0) == "https://a.com/x"
    out = perturb("brand_insertion", "a.com/x", 1, 0)
    assert out.split("/")[1] in {"paypal", "apple", "microsoft", "amazon", "netflix"}
    assert not out.startswith("http")
