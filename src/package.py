"""Phase 11: Build submission_code.zip adhering strictly to README include/exclude rules."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from src.common import ROOT_DIR


def collect_submission_files() -> list[Path]:
    """Collect all allowed submission files and exclude data, .npy, .venv, caches, and logs > 1 MB."""
    files: list[Path] = []

    def add_if_valid(p: Path) -> None:
        if not p.is_file():
            return
        rel = p.relative_to(ROOT_DIR)
        parts = set(rel.parts)
        if parts & {"data", ".venv", ".git", "__pycache__", ".pytest_cache"}:
            return
        if p.suffix in {".npy", ".zip", ".mp4", ".mov", ".mkv", ".avi", ".webm"}:
            return
        if "logs" in rel.parts and p.stat().st_size > 1_000_000:
            return
        files.append(p)

    for single in ("run_all.py", "README.md", "RESULTS_DIGEST.md", "DECISIONS.md", "PROGRESS.md", "env_report.txt"):
        add_if_valid(ROOT_DIR / single)
    for req in ROOT_DIR.glob("requirements*.txt"):
        add_if_valid(req)
    add_if_valid(ROOT_DIR / "splits" / "split_assignments.csv")

    for folder in ("src", "tests", "configs", "figures", "tables", "examples"):
        d = ROOT_DIR / folder
        if d.exists():
            for p in sorted(d.rglob("*")):
                add_if_valid(p)

    res_dir = ROOT_DIR / "results"
    if res_dir.exists():
        for p in sorted(res_dir.rglob("*")):
            if p.suffix in {".csv", ".json"}:
                add_if_valid(p)

    # Deduplicate and sort
    return sorted(set(files), key=lambda p: p.relative_to(ROOT_DIR).as_posix())


def main() -> None:
    parser = argparse.ArgumentParser(description="Build submission_code.zip.")
    parser.add_argument("--dry-run", action="store_true", help="List files without creating ZIP")
    args = parser.parse_args()

    files = collect_submission_files()
    total_raw = sum(p.stat().st_size for p in files)
    for p in files:
        rel = p.relative_to(ROOT_DIR).as_posix()
        assert not rel.startswith("data/"), f"Forbidden data/ file: {rel}"
        assert not rel.endswith(".npy"), f"Forbidden .npy file: {rel}"
        assert ".venv" not in rel, f"Forbidden .venv file: {rel}"
        assert p.stat().st_size <= 10 * 1024 * 1024, f"File > 10 MB: {rel}"

    print(f"Collected {len(files)} files (uncompressed {total_raw / (1024*1024):.2f} MB):")
    for p in files:
        print(f"  {p.relative_to(ROOT_DIR).as_posix()} ({p.stat().st_size} B)")

    if args.dry_run:
        return

    zip_path = ROOT_DIR / "submission_code.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, arcname=p.relative_to(ROOT_DIR).as_posix())

    zip_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {zip_path} ({zip_mb:.2f} MB)")
    assert zip_mb < 50.0, f"ZIP exceeds 50 MB: {zip_mb:.2f} MB"


if __name__ == "__main__":
    main()
