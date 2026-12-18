"""Configuration loading and the on-disk layout of intermediate artefacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import yaml


class Config:
    """Thin wrapper around the YAML configuration.

    All artefacts produced by the pipeline are written below ``work_dir``; the
    methods of this class define where each one lives so that every script uses
    the same layout.
    """

    def __init__(self, raw: Dict[str, Any], path: Path | None = None):
        self.raw = raw
        self.path = path
        self.data_root = Path(raw["data_root"])
        self.work_dir = Path(raw["work_dir"])

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    # ------------------------------------------------------------------ datasets
    @property
    def sources(self) -> List[str]:
        return list(self.raw["datasets"]["sources"])

    @property
    def targets(self) -> List[str]:
        return list(self.raw["datasets"]["targets"])

    @property
    def held_out(self) -> List[str]:
        """Further test sets that are evaluated separately and never enter the 15-transfer means."""
        return list(self.raw["datasets"].get("held_out") or {})

    @property
    def pairs(self) -> List[Tuple[str, str]]:
        """Development transfers: every ordered pair of distinct training sources."""
        return [(i, j) for i in self.sources for j in self.sources if i != j]

    def transfers(self) -> Iterator[Tuple[str, str]]:
        """The 15 evaluation transfers (training source, external test set)."""
        for s in self.sources:
            for t in self.targets:
                yield s, t

    def dataset_file(self, name: str) -> Path:
        d = self.raw["datasets"]
        if name in d["sources"]:
            return self.data_root / d["sources"][name]
        if name in d["targets"]:
            return self.data_root / d["targets"][name]
        if name in (d.get("held_out") or {}):
            return self.data_root / d["held_out"][name]
        raise KeyError(f"Unknown dataset: {name}")

    @property
    def corpus_file(self) -> Path:
        return self.data_root / self.raw["datasets"]["corpus"]

    # ------------------------------------------------------------------ work layout
    def dataset_dir(self, name: str) -> Path:
        return self.work_dir / "data" / name

    @property
    def corpus_dir(self) -> Path:
        return self.work_dir / "data" / "corpus"

    def dev_rows_file(self, source: str, target: str) -> Path:
        return self.work_dir / "data" / "dev_rows" / f"{source}__{target}.npy"

    def calibration_keep_file(self, source: str, target: str) -> Path:
        return self.work_dir / "data" / "calibration_keep" / f"{source}__{target}.npz"

    def encoder_dir(self, seed: int, objective: str = "contrastive") -> Path:
        prefix = "" if objective == "contrastive" else f"{objective}_"
        return self.work_dir / "encoders" / f"{prefix}seed{seed}"

    def encoder_path(self, name: str) -> str:
        """Encoder names: ``pretrained`` (the base model), ``seed<k>`` (contrastive
        adaptation, the proposed Stage I) or ``supervised<k>`` (ablation)."""
        if name == "pretrained":
            return self.raw["encoder"]["base_model"]
        if name.startswith("supervised"):
            return str(self.encoder_dir(int(name[len("supervised"):]), "supervised"))
        return str(self.encoder_dir(int(name.replace("seed", ""))))

    def embedding_file(self, encoder: str, name: str) -> Path:
        return self.work_dir / "embeddings" / encoder / f"{name}.npy"

    def model_dir(self, readout: str, seed: int, source: str) -> Path:
        return self.work_dir / "models" / readout / f"seed{seed}" / source

    def prediction_file(self, readout: str, tag: str, split: str, source: str, target: str) -> Path:
        return self.work_dir / "predictions" / readout / tag / split / f"{source}__{target}.npz"

    def memory_dir(self, space: str) -> Path:
        return self.work_dir / "memory" / space

    def memory_score_file(self, name: str) -> Path:
        return self.memory_dir("adapted") / "scores" / f"{name}.npz"

    def llm_dir(self) -> Path:
        return self.work_dir / "llm"

    def results_dir(self) -> Path:
        return self.work_dir / "results"


def load_config(path: str | Path) -> Config:
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Config(raw, path)


def write_json(path: str | Path, obj: Any) -> None:
    """Atomic JSON write."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
    tmp.replace(path)
