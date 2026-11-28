"""Phase validation checks (python -m src.validate --phase N)."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from src.common import (
    CONFIG_PATH,
    ROOT_DIR,
    load_config,
    resolve_torch_dtype,
    seed_everything,
    setup_logging,
)


def check_phase_1(download_q05: bool = True) -> bool:
    """Run Section 6.3 & Phase 1 environment checks, download models, and test q15 inference."""
    import os
    import datasets
    import sklearn
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger, log_path = setup_logging("validate_phase1")
    cfg = load_config(CONFIG_PATH)
    seed_everything(cfg["seeds"]["global"])

    hf_home = Path(os.environ.get("HF_HOME", "C:/hf_cache"))
    hf_home.mkdir(parents=True, exist_ok=True)

    proj_usage = shutil.disk_usage(ROOT_DIR)
    hf_usage = shutil.disk_usage(hf_home)

    cuda_avail = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "NONE"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if cuda_avail
        else 0.0
    )
    bf16_ok = bool(torch.cuda.is_bf16_supported()) if cuda_avail else False
    chosen_dtype = resolve_torch_dtype(cfg["dtype"])

    lines = [
        "=== CS 388 Topic 4B Environment Report ===",
        f"python: {sys.version.split()[0]}",
        f"torch: {torch.__version__}",
        f"cuda_available: {cuda_avail}",
        f"gpu_name: {gpu_name}",
        f"total_vram_gb: {vram_gb}",
        f"bf16_supported: {bf16_ok}",
        f"chosen_dtype: {chosen_dtype}",
        f"transformers: {transformers.__version__}",
        f"datasets: {datasets.__version__}",
        f"sklearn: {sklearn.__version__}",
        f"project_dir: {ROOT_DIR}",
        f"project_free_gb: {round(proj_usage.free / (1024**3), 2)}",
        f"hf_home: {hf_home}",
        f"hf_home_free_gb: {round(hf_usage.free / (1024**3), 2)}",
    ]

    q15_id = cfg["models"]["q15"]["hf_id"]
    q05_id = cfg["models"]["q05"]["hf_id"]

    logger.info("Downloading tokenizers for %s and %s...", q15_id, q05_id)
    tok_q15 = AutoTokenizer.from_pretrained(q15_id)
    _ = AutoTokenizer.from_pretrained(q05_id)

    logger.info("Downloading and loading %s in %s...", q15_id, chosen_dtype)
    if cuda_avail:
        torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(
        q15_id,
        dtype=chosen_dtype,
        device_map="auto" if cuda_avail else None,
        attn_implementation="sdpa",
    )
    model.eval()

    prompt_msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 2+2? Answer with a number."},
    ]
    prompt_text = tok_q15.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True
    )
    inputs = tok_q15(prompt_text, return_tensors="pt")
    if cuda_avail:
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=16,
            do_sample=False,
            use_cache=False,
        )
    gen_ids = out[0, inputs["input_ids"].shape[1] :]
    gen_text = tok_q15.decode(gen_ids, skip_special_tokens=True).strip()
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3) if cuda_avail else 0.0
    )

    lines.extend(
        [
            f"q15_test_prompt: What is 2+2? Answer with a number.",
            f"q15_test_output: {gen_text}",
            f"q15_peak_vram_gb: {peak_vram_gb}",
            f"q15_num_hidden_layers: {model.config.num_hidden_layers}",
            f"q15_hidden_size: {model.config.hidden_size}",
        ]
    )

    del model
    if cuda_avail:
        torch.cuda.empty_cache()

    if download_q05 and (hf_usage.free / (1024**3)) >= 15.0:
        logger.info("Disk has >= 15 GB free; pre-downloading %s weights...", q05_id)
        m05 = AutoModelForCausalLM.from_pretrained(q05_id, dtype=chosen_dtype)
        lines.append(
            f"q05_downloaded: true (layers={m05.config.num_hidden_layers}, hidden_size={m05.config.hidden_size})"
        )
        del m05
    else:
        lines.append("q05_downloaded: skipped")

    report = "\n".join(lines) + "\n"
    report_path = ROOT_DIR / "env_report.txt"
    report_path.write_text(report, encoding="utf-8")
    logger.info("\n%s", report)
    logger.info("Wrote %s and log %s", report_path, log_path)

    passed = cuda_avail and ("4" in gen_text)
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate project phases.")
    parser.add_argument("--phase", type=int, required=True, help="Phase number (1-11)")
    args = parser.parse_args()

    if args.phase == 1:
        ok = check_phase_1()
        if not ok:
            sys.exit(1)
    else:
        raise NotImplementedError(f"Validation for phase {args.phase} not yet implemented.")


if __name__ == "__main__":
    main()
