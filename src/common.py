"""Shared utilities for CS 388 Final Project (Topic 4B): Uncertainty and Calibration."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Configure HF cache and Windows-friendly environment defaults before importing transformers/datasets.
if "HF_HOME" not in os.environ:
    default_hf = Path("C:/hf_cache")
    os.environ["HF_HOME"] = str(default_hf)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "configs" / "config.yaml"
DATA_DIR = ROOT_DIR / "data"
SPLITS_DIR = ROOT_DIR / "splits"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"
TABLES_DIR = ROOT_DIR / "tables"
EXAMPLES_DIR = ROOT_DIR / "examples"
LOGS_DIR = ROOT_DIR / "logs"

LETTERS = ("A", "B", "C", "D")
SYSTEM_MESSAGE = "You are a helpful assistant."

MMLU_CATEGORIES = {
    "STEM": [
        "abstract_algebra",
        "astronomy",
        "college_biology",
        "college_chemistry",
        "college_computer_science",
        "college_mathematics",
        "college_physics",
        "computer_security",
        "conceptual_physics",
        "electrical_engineering",
        "elementary_mathematics",
        "high_school_biology",
        "high_school_chemistry",
        "high_school_computer_science",
        "high_school_mathematics",
        "high_school_physics",
        "high_school_statistics",
        "machine_learning",
    ],
    "humanities": [
        "formal_logic",
        "high_school_european_history",
        "high_school_us_history",
        "high_school_world_history",
        "international_law",
        "jurisprudence",
        "logical_fallacies",
        "moral_disputes",
        "moral_scenarios",
        "philosophy",
        "prehistory",
        "professional_law",
        "world_religions",
    ],
    "social_sciences": [
        "econometrics",
        "high_school_geography",
        "high_school_government_and_politics",
        "high_school_macroeconomics",
        "high_school_microeconomics",
        "high_school_psychology",
        "human_sexuality",
        "professional_psychology",
        "public_relations",
        "security_studies",
        "sociology",
        "us_foreign_policy",
    ],
    "other": [
        "anatomy",
        "business_ethics",
        "clinical_knowledge",
        "college_medicine",
        "global_facts",
        "human_aging",
        "management",
        "marketing",
        "medical_genetics",
        "miscellaneous",
        "nutrition",
        "professional_accounting",
        "professional_medicine",
        "virology",
    ],
}

MMLU_SUBJECT_TO_CATEGORY: dict[str, str] = {
    subj: cat for cat, subjs in MMLU_CATEGORIES.items() for subj in subjs
}


def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if it does not exist, returning the path."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_config(path: Path | str = CONFIG_PATH) -> dict[str, Any]:
    """Load YAML configuration file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (if imported/available) deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def setup_logging(script_name: str) -> tuple[logging.Logger, Path]:
    """Configure root/script logger writing to logs/<script>_<YYYYmmdd-HHMMSS>.log and stdout."""
    ensure_dir(LOGS_DIR)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = LOGS_DIR / f"{script_name}_{ts}.log"

    logger = logging.getLogger(script_name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger, log_path


def get_git_commit_hash() -> str | None:
    """Return current HEAD commit hash, or None if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return None


def get_package_versions() -> dict[str, str]:
    """Collect versions of core runtime packages."""
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for pkg in ("torch", "transformers", "datasets", "accelerate", "sklearn", "scipy", "numpy", "pandas", "matplotlib"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[pkg] = "not_installed"
    return versions


def write_meta_json(
    meta_path: Path,
    *,
    config: dict[str, Any],
    start_time: datetime,
    end_time: datetime,
    row_counts: dict[str, Any],
    seeds: dict[str, Any] | list[int] | int | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a *_meta.json sidecar recording provenance and runtime metadata."""
    ensure_dir(meta_path.parent)
    payload: dict[str, Any] = {
        "start_time_utc": start_time.astimezone(timezone.utc).isoformat(),
        "end_time_utc": end_time.astimezone(timezone.utc).isoformat(),
        "runtime_seconds": round((end_time - start_time).total_seconds(), 3),
        "git_commit": get_git_commit_hash(),
        "package_versions": get_package_versions(),
        "row_counts": row_counts,
        "seeds": seeds,
        "config": config,
    }
    if extra:
        payload["extra"] = extra
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return meta_path


def resolve_torch_dtype(dtype_setting: str = "auto"):
    """Resolve PyTorch dtype according to config ('auto' -> bf16 if supported else fp16)."""
    import torch

    if dtype_setting == "auto":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype_setting not in mapping:
        raise ValueError(f"Unsupported dtype setting: {dtype_setting}")
    return mapping[dtype_setting]


def format_subject_readable(subject: str) -> str:
    """Convert underscore-separated subject slug into readable words."""
    return subject.replace("_", " ").strip()


def build_mc_user_content(subject: str, question: str, choices: list[str] | tuple[str, ...], include_instruction: bool = True) -> str:
    """Build Section 9.1 user message text for a 4-option multiple-choice question."""
    if len(choices) != 4:
        raise ValueError(f"Expected 4 choices, got {len(choices)}")
    subj_str = format_subject_readable(subject)
    q_str = question.strip()
    c_strs = [c.strip() for c in choices]
    lines = [
        f"The following is a multiple choice question about {subj_str}.",
        "",
        q_str,
        f"A. {c_strs[0]}",
        f"B. {c_strs[1]}",
        f"C. {c_strs[2]}",
        f"D. {c_strs[3]}",
    ]
    if include_instruction:
        lines.extend(["", "Answer with only the letter (A, B, C, or D) of the correct option."])
    return "\n".join(lines)


def build_mc_prompt(
    tokenizer: Any,
    subject: str,
    question: str,
    choices: list[str] | tuple[str, ...],
    prompt_format: str = "primary",
) -> str:
    """Render Section 9.1 multiple-choice prompt using the tokenizer chat template."""
    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": build_mc_user_content(subject, question, choices, include_instruction=True)},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if prompt_format == "fallback":
        prompt = prompt + "The answer is"
    elif prompt_format != "primary":
        raise ValueError(f"Unknown prompt_format: {prompt_format}")
    return prompt


def build_verbal_prompt(
    tokenizer: Any,
    subject: str,
    question: str,
    choices: list[str] | tuple[str, ...],
    pred_letter: str,
) -> str:
    """Render Section 9.2 two-turn verbal confidence prompt."""
    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": build_mc_user_content(subject, question, choices, include_instruction=True)},
        {"role": "assistant", "content": pred_letter},
        {
            "role": "user",
            "content": (
                "How confident are you that your answer is correct? "
                "Respond with only a number between 0 and 100, where 0 means certainly wrong "
                "and 100 means certainly correct."
            ),
        },
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def build_ptrue_prompt(
    tokenizer: Any,
    subject: str,
    question: str,
    choices: list[str] | tuple[str, ...],
    pred_letter: str,
    pred_choice_text: str,
) -> str:
    """Render Section 9.3 P(True) prompt."""
    base_user = build_mc_user_content(subject, question, choices, include_instruction=False)
    user_content = (
        f"{base_user}\n\n"
        f"Proposed answer: {pred_letter}. {pred_choice_text.strip()}\n"
        "Is the proposed answer correct? Answer with only True or False."
    )
    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": user_content},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts."""
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path | str, rows: list[dict[str, Any]]) -> Path:
    """Write a list of dicts to a JSONL file."""
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return p


def sha256_file(path: Path | str) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
