"""Stage III: retrieval-grounded language model judgement.

For an escalated URL the language model receives the URL and up to eight
labelled corpus URLs retrieved by similarity in the pre-trained encoder space.
Its score is the probability mass of "Yes" relative to "Yes" + "No" among the
top first-token candidates, read directly from the log-probabilities rather
than from generated text.
"""
from __future__ import annotations

import math
import time
from typing import List, Optional, Sequence

import numpy as np

from .data import match_key

SYSTEM_PROMPT = "You are an experienced security analyst who classifies URLs."

URL_ONLY_PROMPT = (
    "Decide whether the following URL is a phishing URL. Use your knowledge of legitimate websites, brands, domain names, "
    "hosting services and common phishing tactics.\n\nURL: {url}\n\nAnswer with only one word: Yes if it is phishing, "
    "No if it is legitimate."
)

GROUNDED_PROMPT = (
    "Decide whether the following URL is a phishing URL. Use your knowledge of legitimate websites, brands, domain names, "
    "hosting services and common phishing tactics. For reference, here are labelled URLs from a large verified collection "
    "that are similar to it. They are examples from other sites, not the same URL, and they can be misleading.\n\n"
    "Similar labelled URLs:\n{evidence}\n\nURL: {url}\n\n"
    "Answer with only one word: Yes if it is phishing, No if it is legitimate."
)


def format_evidence(query_url: str, neighbour_rows: Sequence[int], similarities: Sequence[float],
                    corpus_urls: np.ndarray, corpus_labels: np.ndarray, shown: int = 8, max_chars: int = 150) -> str:
    """Numbered evidence lines. Candidates that are the query itself up to scheme,
    ``www.`` and a trailing slash are skipped."""
    key = match_key(query_url)
    lines: List[str] = []
    for row, sim in zip(neighbour_rows, similarities):
        url = str(corpus_urls[row])
        if match_key(url) == key:
            continue
        label = "phishing" if corpus_labels[row] == 1 else "legitimate"
        lines.append(f"{len(lines) + 1}. {url[:max_chars]} — {label} (similarity {sim:.2f})")
        if len(lines) == shown:
            break
    return "\n".join(lines)


def build_prompts(tokenizer, urls: Sequence[str], evidence: Optional[Sequence[str]] = None,
                  max_url_chars: int = 500) -> List[str]:
    """Chat-formatted prompts; ``evidence=None`` gives the URL-only variant."""
    prompts = []
    for i, url in enumerate(urls):
        if evidence is None:
            user = URL_ONLY_PROMPT.format(url=str(url)[:max_url_chars])
        else:
            user = GROUNDED_PROMPT.format(evidence=evidence[i], url=str(url)[:max_url_chars])
        prompts.append(tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True))
    return prompts


def yes_probability(top_logprobs) -> float:
    """P(Yes) / (P(Yes) + P(No)) over the first-token candidates; 0.5 if neither appears."""
    p_yes = p_no = 0.0
    for candidate in top_logprobs.values():
        token = candidate.decoded_token.strip().lower()
        if token == "yes":
            p_yes += math.exp(candidate.logprob)
        elif token == "no":
            p_no += math.exp(candidate.logprob)
    return p_yes / (p_yes + p_no) if p_yes + p_no > 0 else 0.5


class LanguageModelJudge:
    """Locally served language model (vLLM) scored from first-token log-probabilities."""

    def __init__(self, llm_cfg: dict):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self.cfg = llm_cfg
        self.tokenizer = AutoTokenizer.from_pretrained(llm_cfg["model"])
        self.model = LLM(model=llm_cfg["model"], dtype=llm_cfg["dtype"], quantization=llm_cfg["quantization"],
                         gpu_memory_utilization=llm_cfg["gpu_memory_utilization"],
                         max_model_len=llm_cfg["max_model_len"], seed=llm_cfg["seed"])
        self.sampling = SamplingParams(temperature=0.0, max_tokens=1, logprobs=llm_cfg["top_logprobs"])

    def score(self, urls: Sequence[str], evidence: Optional[Sequence[str]] = None) -> dict:
        prompts = build_prompts(self.tokenizer, urls, evidence, self.cfg["max_url_chars"])
        started = time.monotonic()
        outputs = self.model.generate(prompts, self.sampling)
        seconds = time.monotonic() - started
        probs = np.array([yes_probability(o.outputs[0].logprobs[0]) for o in outputs])
        return {"probability": probs, "seconds": seconds}
