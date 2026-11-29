"""Orchestrator script to run project phases 1-11 in order."""

from __future__ import annotations

import argparse
import subprocess
import sys


def run_cmd(cmd: list[str]) -> None:
    """Run a command and raise if it exits non-zero."""
    print(f">>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run CS 388 Topic 4B pipeline phases (1-11).",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--phase",
        required=True,
        choices=[
            "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11",
            "env", "data", "extract", "verbal", "ptrue", "calibrate",
            "probes", "evaluate", "transfer", "analysis", "package",
        ],
        help=(
            "Phase number or name:\n"
            "  1 / env       : Environment & GPU check\n"
            "  2 / data      : Download MMLU/ARC & frozen splits\n"
            "  3 / extract   : Forward pass + hidden states (q15)\n"
            "  4             : Forward pass (q15rand, q05)\n"
            "  5 / verbal    : Verbal confidence (+ ptrue)\n"
            "  6 / calibrate : Unit tests & temperature scaling\n"
            "  7 / probes    : Text baseline, subject prior, per-layer probes\n"
            "  8 / evaluate  : Main metrics, selective, within-subject, transfer\n"
            "  9 / analysis  : Analysis, plots, tables, RESULTS_DIGEST.md\n"
            "  10            : Robustness (seeds 43/44), q05, P1 items\n"
            "  11 / package  : Build submission_code.zip"
        ),
    )
    parser.add_argument("--model", type=str, default="q15", choices=["q15", "q15rand", "q05"])
    parser.add_argument("--dataset", type=str, default="all", choices=["mmlu", "arc", "all"])
    parser.add_argument("--split_seed", type=int, default=42, choices=[42, 43, 44])
    args = parser.parse_args()

    py = sys.executable
    p = args.phase
    if p in ("1", "env"):
        run_cmd([py, "-m", "src.validate", "--phase", "1"])
    elif p in ("2", "data"):
        run_cmd([py, "-m", "src.data"])
        run_cmd([py, "-m", "src.validate", "--phase", "2"])
    elif p in ("3", "extract"):
        run_cmd([py, "-m", "src.extract", "--model", args.model, "--dataset", args.dataset, "--resume"])
        run_cmd([py, "-m", "src.validate", "--phase", "3", "--model", args.model])
    elif p == "4":
        run_cmd([py, "-m", "src.extract", "--model", "q15rand", "--dataset", "all", "--resume"])
        run_cmd([py, "-m", "src.validate", "--phase", "3", "--model", "q15rand"])
    elif p in ("5", "verbal"):
        run_cmd([py, "-m", "src.verbal", "--model", args.model])
    elif p == "ptrue":
        run_cmd([py, "-m", "src.ptrue", "--model", args.model])
    elif p in ("6", "calibrate"):
        run_cmd([py, "-m", "pytest", "-q", "tests/test_metrics.py"])
        run_cmd([py, "-m", "src.calibrate", "--model", args.model, "--split_seed", str(args.split_seed)])
    elif p in ("7", "probes"):
        run_cmd([py, "-m", "src.text_baseline", "--model", args.model, "--split_seed", str(args.split_seed)])
        run_cmd([py, "-m", "src.probes", "--model", args.model, "--split_seed", str(args.split_seed)])
    elif p in ("8", "evaluate"):
        run_cmd([py, "-m", "src.evaluate", "--model", args.model, "--split_seed", str(args.split_seed)])
        if args.model == "q15":
            run_cmd([py, "-m", "src.transfer", "--model", args.model, "--split_seed", str(args.split_seed)])
    elif p == "transfer":
        run_cmd([py, "-m", "src.transfer", "--model", "q15", "--split_seed", str(args.split_seed)])
    elif p in ("9", "analysis"):
        run_cmd([py, "-m", "src.analysis", "--model", "q15", "--split_seed", str(args.split_seed)])
        run_cmd([py, "-m", "src.plots", "--split_seed", str(args.split_seed)])
        run_cmd([py, "-m", "src.tables", "--split_seed", str(args.split_seed)])
        run_cmd([py, "-m", "src.digest"])
    elif p == "10":
        for s in (43, 44):
            run_cmd([py, "-m", "src.calibrate", "--model", "q15", "--split_seed", str(s)])
            run_cmd([py, "-m", "src.text_baseline", "--model", "q15", "--split_seed", str(s)])
            run_cmd([py, "-m", "src.probes", "--model", "q15", "--split_seed", str(s)])
            run_cmd([py, "-m", "src.evaluate", "--model", "q15", "--split_seed", str(s), "--main-only"])
    elif p in ("11", "package"):
        run_cmd([py, "-m", "src.package"])


if __name__ == "__main__":
    main()
