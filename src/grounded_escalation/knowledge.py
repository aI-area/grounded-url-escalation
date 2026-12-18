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
from typing import List, Optional, Sequence, Tuple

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

# Wording used only in the prompt-sensitivity analysis (analysis/llm_sensitivity.py).
ALTERNATIVE_PROMPT = (
    "You are given a URL and several labelled URLs that resemble it. Judge whether the given URL belongs to a phishing "
    "site. Weigh the labelled URLs against what you know about brands, registered domains and hosting providers.\n\n"
    "Labelled URLs:\n{evidence}\n\nURL to judge: {url}\n\n"
    "Reply with a single word, Yes for phishing or No for legitimate."
)

Example = Tuple[str, int, float]  # (URL, label, similarity)


def select_evidence(query_url: str, neighbour_rows: Sequence[int], similarities: Sequence[float],
                    corpus_urls: np.ndarray, corpus_labels: np.ndarray, shown: int = 8,
                    max_chars: int = 150) -> List[Example]:
    """The first ``shown`` retrieved corpus URLs, skipping candidates that are the
    query itself up to scheme, ``www.`` and a trailing slash."""
    key = match_key(query_url)
    out: List[Example] = []
    for row, sim in zip(neighbour_rows, similarities):
        url = str(corpus_urls[row])
        if match_key(url) == key:
            continue
        out.append((url[:max_chars], int(corpus_labels[row]), float(sim)))
        if len(out) == shown:
            break
    return out


def evidence_lines(examples: Sequence[Example], similarity: bool = True) -> str:
    """Numbered evidence lines, e.g. ``1. http://... — phishing (similarity 0.83)``."""
    return "\n".join(f"{n}. {url} — {'phishing' if label == 1 else 'legitimate'}"
                     + (f" (similarity {sim:.2f})" if similarity else "")
                     for n, (url, label, sim) in enumerate(examples, 1))


def format_evidence(query_url: str, neighbour_rows: Sequence[int], similarities: Sequence[float],
                    corpus_urls: np.ndarray, corpus_labels: np.ndarray, shown: int = 8, max_chars: int = 150) -> str:
    """Numbered evidence lines of the retrieved examples shown to the language model."""
    return evidence_lines(select_evidence(query_url, neighbour_rows, similarities, corpus_urls, corpus_labels,
                                          shown, max_chars))


def user_messages(urls: Sequence[str], evidence: Optional[Sequence[str]] = None, max_url_chars: int = 500,
                  template: Optional[str] = None) -> List[str]:
    """User turns; ``evidence=None`` gives the URL-only variant."""
    if evidence is None:
        return [URL_ONLY_PROMPT.format(url=str(u)[:max_url_chars]) for u in urls]
    template = template or GROUNDED_PROMPT
    return [template.format(evidence=e, url=str(u)[:max_url_chars]) for u, e in zip(urls, evidence)]


def build_prompts(tokenizer, urls: Sequence[str], evidence: Optional[Sequence[str]] = None,
                  max_url_chars: int = 500) -> List[str]:
    """Chat-formatted prompts; ``evidence=None`` gives the URL-only variant."""
    return chat_prompts(tokenizer, user_messages(urls, evidence, max_url_chars))


def chat_prompts(tokenizer, users: Sequence[str]) -> List[str]:
    return [tokenizer.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": u}],
                                          tokenize=False, add_generation_prompt=True) for u in users]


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
    """Locally served language model (vLLM) scored from first-token log-probabilities.

    ``token_ids: true`` in the configuration passes every prompt as token ids
    without adding special tokens, so a chat template that already starts with
    the start token does not receive a second one (needed for Mistral models).
    """

    def __init__(self, llm_cfg: dict):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self.cfg = llm_cfg
        extra = {"fix_mistral_regex": True} if llm_cfg.get("fix_mistral_regex") else {}
        self.tokenizer = AutoTokenizer.from_pretrained(llm_cfg["model"], **extra)
        self.model = LLM(model=llm_cfg["model"], dtype=llm_cfg["dtype"], quantization=llm_cfg.get("quantization"),
                         gpu_memory_utilization=llm_cfg["gpu_memory_utilization"],
                         max_model_len=llm_cfg["max_model_len"], seed=llm_cfg["seed"])
        self.sampling = SamplingParams(temperature=0.0, max_tokens=1, logprobs=llm_cfg["top_logprobs"])

    def _prompts(self, users: Sequence[str]) -> list:
        prompts = chat_prompts(self.tokenizer, users)
        if self.cfg.get("token_ids"):
            prompts = [{"prompt_token_ids": self.tokenizer(p, add_special_tokens=False).input_ids} for p in prompts]
        return prompts

    def score_messages(self, users: Sequence[str], batch: Optional[int] = None) -> dict:
        """Scores of ready-made user turns; ``batch=1`` sends one request at a time
        and also returns the time of every request in milliseconds."""
        prompts = self._prompts(users)
        started = time.monotonic()
        if batch is None:
            outputs = self.model.generate(prompts, self.sampling, use_tqdm=False)
            per_request = None
        else:
            outputs, per_request = [], []
            for s in range(0, len(prompts), batch):
                t0 = time.perf_counter()
                outputs += self.model.generate(prompts[s:s + batch], self.sampling, use_tqdm=False)
                per_request.append(1000 * (time.perf_counter() - t0))
        seconds = time.monotonic() - started
        probs = np.array([yes_probability(o.outputs[0].logprobs[0]) for o in outputs])
        return {"probability": probs, "seconds": seconds, "ms_per_request": per_request}

    def score(self, urls: Sequence[str], evidence: Optional[Sequence[str]] = None) -> dict:
        return self.score_messages(user_messages(urls, evidence, self.cfg["max_url_chars"]))
