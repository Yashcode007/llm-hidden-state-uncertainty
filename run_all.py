"""Orchestrator script to run project phases in order."""

from __future__ import annotations

import argparse
import subprocess
import sys


def run_cmd(cmd: list[str]) -> None:
    """Run a command and raise if it exits non-zero."""
    print(f">>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CS 388 Topic 4B pipeline phases.")
    parser.add_argument("--phase", type=str, required=True, help="Phase name or number")
    parser.add_argument("--model", type=str, default="q15", help="Model tag (q15, q15rand, q05)")
    parser.add_argument("--dataset", type=str, default="mmlu", help="Dataset (mmlu, arc)")
    args = parser.parse_args()

    py = sys.executable
    if args.phase in ("1", "env"):
        run_cmd([py, "-m", "src.validate", "--phase", "1"])
    elif args.phase in ("2", "data"):
        run_cmd([py, "-m", "src.data"])
        run_cmd([py, "-m", "src.validate", "--phase", "2"])
    elif args.phase in ("3", "extract"):
        run_cmd([py, "-m", "src.extract", "--model", args.model, "--dataset", args.dataset])
        run_cmd([py, "-m", "src.validate", "--phase", "3", "--model", args.model])
    else:
        raise ValueError(f"Phase {args.phase} is not wired yet.")


if __name__ == "__main__":
    main()
