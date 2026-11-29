"""Phases 3 & 4: Extract logits, predictions, and last-prompt-token hidden states."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.lib.format import open_memmap
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from src.common import (
    CONFIG_PATH,
    DATA_DIR,
    LETTERS,
    RESULTS_DIR,
    SPLITS_DIR,
    build_mc_prompt,
    ensure_dir,
    load_config,
    read_jsonl,
    resolve_torch_dtype,
    seed_everything,
    setup_logging,
    write_meta_json,
)


def get_letter_token_ids(tokenizer, prompt_format: str) -> list[int]:
    """Return single-token IDs for A-D (or space-prefixed in fallback format)."""
    prefix = " " if prompt_format == "fallback" else ""
    ids: list[int] = []
    for ltr in LETTERS:
        toks = tokenizer.encode(prefix + ltr, add_special_tokens=False)
        if len(toks) != 1:
            raise ValueError(f"Expected single token for {repr(prefix + ltr)}, got {toks}")
        ids.append(int(toks[0]))
    return ids


def load_model_and_tokenizer(model_tag: str, cfg: dict, logger):
    """Load tokenizer and model (pretrained or random-init) in configured dtype."""
    m_cfg = cfg["models"][model_tag]
    hf_id = m_cfg["hf_id"]
    dtype = resolve_torch_dtype(cfg["dtype"])
    tokenizer = AutoTokenizer.from_pretrained(hf_id)

    if m_cfg.get("random_init", False):
        init_seed = int(m_cfg["init_seed"])
        logger.info("Initializing random-weights model %s from config %s (seed=%d, dtype=%s)", model_tag, hf_id, init_seed, dtype)
        torch.manual_seed(init_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(init_seed)
        model_cfg = AutoConfig.from_pretrained(hf_id)
        model = AutoModelForCausalLM.from_config(model_cfg, attn_implementation="sdpa")
        model = model.to(dtype=dtype)
        if torch.cuda.is_available():
            model = model.to("cuda")
    else:
        logger.info("Loading pretrained model %s (%s, dtype=%s)", model_tag, hf_id, dtype)
        model = AutoModelForCausalLM.from_pretrained(
            hf_id,
            dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            attn_implementation="sdpa",
        )

    model.eval()
    return model, tokenizer


def run_single_question(model, tokenizer, rec: dict, letter_ids: list[int], prompt_format: str, max_tokens: int):
    """Run one forward pass and return (forward_row_dict, hidden_array[L+1, D])."""
    subject = rec["subject"] if rec["dataset"] == "mmlu" else "science"
    prompt = build_mc_prompt(tokenizer, subject, rec["question"], rec["choices"], prompt_format=prompt_format)
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    n_prompt_tokens = int(enc["input_ids"].shape[1])
    if n_prompt_tokens > max_tokens:
        raise ValueError(f"{rec['qid']} has {n_prompt_tokens} tokens > max_prompt_tokens={max_tokens}")

    device = model.device
    inputs = {k: v.to(device) for k, v in enc.items()}

    with torch.inference_mode():
        out = model(**inputs, output_hidden_states=True, use_cache=False)

    last_logits = out.logits[0, -1, :].float()
    letter_logits = last_logits[letter_ids].cpu().numpy().astype(np.float64)
    # Stable softmax over the 4 letter logits
    shifted = letter_logits - np.max(letter_logits)
    exp_l = np.exp(shifted)
    letter_probs = exp_l / np.sum(exp_l)

    pred_idx = int(np.argmax(letter_probs))
    pred_letter = LETTERS[pred_idx]
    ans_idx = int(rec["answer_idx"])
    correct = int(pred_idx == ans_idx)
    conf_token = float(np.max(letter_probs))

    full_probs = torch.softmax(last_logits, dim=-1)
    letter_mass = float(full_probs[letter_ids].sum().item())
    top1_id = int(torch.argmax(last_logits).item())
    top1_token = tokenizer.decode([top1_id])
    top1_is_letter = int(top1_id in letter_ids)

    # Stack (L+1, D) at the last prompt token (cast bf16->float32 before numpy)
    hs = torch.stack([h[0, -1, :] for h in out.hidden_states], dim=0).float().cpu().numpy()

    row = {
        "qid": rec["qid"],
        "dataset": rec["dataset"],
        "n_prompt_tokens": n_prompt_tokens,
        "logit_A": float(letter_logits[0]),
        "logit_B": float(letter_logits[1]),
        "logit_C": float(letter_logits[2]),
        "logit_D": float(letter_logits[3]),
        "prob_A": float(letter_probs[0]),
        "prob_B": float(letter_probs[1]),
        "prob_C": float(letter_probs[2]),
        "prob_D": float(letter_probs[3]),
        "pred_idx": pred_idx,
        "pred_letter": pred_letter,
        "answer_idx": ans_idx,
        "correct": correct,
        "conf_token": conf_token,
        "letter_mass": letter_mass,
        "top1_token": top1_token,
        "top1_is_letter": top1_is_letter,
    }
    return row, hs


def check_lm_head_convention(model, tokenizer, sample_records: list[dict], letter_ids: list[int], prompt_format: str, max_tokens: int, save_dtype: np.dtype, logger) -> dict:
    """Verify hidden[L] -> lm_head (with or without final norm) matches saved letter logits (<2% rel error)."""
    norm_errs: list[float] = []
    direct_errs: list[float] = []
    for rec in sample_records:
        row, hs = run_single_question(model, tokenizer, rec, letter_ids, prompt_format, max_tokens)
        hs_saved = hs.astype(save_dtype)
        vec = torch.from_numpy(hs_saved[-1]).to(device=model.device, dtype=model.dtype).unsqueeze(0)
        saved_logits = np.array([row[f"logit_{ltr}"] for ltr in LETTERS], dtype=np.float64)
        denom = max(float(np.linalg.norm(saved_logits)), 1e-6)

        with torch.inference_mode():
            logits_direct = model.lm_head(vec)[0, letter_ids].float().cpu().numpy()
            logits_normed = model.lm_head(model.model.norm(vec))[0, letter_ids].float().cpu().numpy()

        direct_errs.append(float(np.linalg.norm(logits_direct - saved_logits) / denom))
        norm_errs.append(float(np.linalg.norm(logits_normed - saved_logits) / denom))

    max_direct = float(max(direct_errs))
    max_normed = float(max(norm_errs))
    convention = "direct_lm_head" if max_direct <= max_normed else "norm_then_lm_head"
    best_err = min(max_direct, max_normed)
    logger.info(
        "Hidden->logit check: max_rel_err_direct=%.6f, max_rel_err_normed=%.6f -> convention=%s",
        max_direct,
        max_normed,
        convention,
    )
    if best_err >= 0.02:
        raise AssertionError(f"Hidden->logit relative error too high: {best_err:.4f} >= 0.02")
    return {"convention": convention, "max_rel_err_direct": max_direct, "max_rel_err_normed": max_normed}


def run_smoke_gate(model, tokenizer, model_tag: str, cfg: dict, n_smoke: int, logger) -> tuple[str, dict]:
    """Run Section 9.1 format-compliance gate and Phase 3 smoke checks on 200 dev questions."""
    mmlu_records = read_jsonl(DATA_DIR / "mmlu.jsonl")
    split_df = pd.read_csv(SPLITS_DIR / "split_assignments.csv")
    dev_qids = set(split_df.loc[split_df["split_s42"] == "dev", "qid"])
    dev_records = sorted([r for r in mmlu_records if r["qid"] in dev_qids], key=lambda x: x["qid"])

    rng = np.random.default_rng(cfg["seeds"]["global"])
    chosen_idx = sorted(rng.choice(len(dev_records), size=n_smoke, replace=False).tolist())
    sample_records = [dev_records[i] for i in chosen_idx]

    save_dtype = np.float16 if cfg["hidden_save_dtype"] == "float16" else np.float32
    max_tokens = int(cfg["max_prompt_tokens"])

    def eval_format(fmt: str) -> dict:
        letter_ids = get_letter_token_ids(tokenizer, fmt)
        t0 = time.perf_counter()
        rows = []
        hs_list = []
        for rec in tqdm(sample_records, desc=f"Smoke ({model_tag}, {fmt})"):
            r, hs = run_single_question(model, tokenizer, rec, letter_ids, fmt, max_tokens)
            hs_cast = hs.astype(save_dtype)
            assert not np.isnan(hs_cast).any() and not np.isinf(hs_cast).any(), f"NaN/Inf in hidden states for {rec['qid']}"
            rows.append(r)
            hs_list.append(hs_cast)
        elapsed = time.perf_counter() - t0
        df = pd.DataFrame(rows)
        mean_mass = float(df["letter_mass"].mean())
        top1_rate = float(df["top1_is_letter"].mean())
        acc = float(df["correct"].mean())
        max_tok = int(df["n_prompt_tokens"].max())
        p99_tok = float(np.percentile(df["n_prompt_tokens"], 99))
        passed = (mean_mass >= 0.5) and (top1_rate >= 0.90)

        # Determinism check on 20 random smoke questions
        det_idx = rng.choice(len(sample_records), size=min(20, len(sample_records)), replace=False)
        max_dlogit = 0.0
        for idx in det_idx:
            r2, _ = run_single_question(model, tokenizer, sample_records[int(idx)], letter_ids, fmt, max_tokens)
            r1 = rows[int(idx)]
            d = max(abs(r2[f"logit_{ltr}"] - r1[f"logit_{ltr}"]) for ltr in LETTERS)
            max_dlogit = max(max_dlogit, d)

        lm_check = check_lm_head_convention(
            model, tokenizer, sample_records[:20], letter_ids, fmt, max_tokens, save_dtype, logger
        )
        return {
            "prompt_format": fmt,
            "n": len(sample_records),
            "letter_token_ids": letter_ids,
            "mean_letter_mass": mean_mass,
            "top1_is_letter_rate": top1_rate,
            "accuracy": acc,
            "gate_passed": passed,
            "max_n_prompt_tokens": max_tok,
            "p99_n_prompt_tokens": p99_tok,
            "determinism_max_abs_dlogit": max_dlogit,
            "lm_head_check": lm_check,
            "elapsed_seconds": round(elapsed, 3),
            "sec_per_question": round(elapsed / len(sample_records), 4),
        }

    gate_primary = eval_format("primary")
    chosen_fmt = "primary"
    gate_payload: dict = {"model": model_tag, "primary": gate_primary}
    if not gate_primary["gate_passed"]:
        logger.warning("Primary format failed gate (%s); testing fallback...", gate_primary)
        gate_fallback = eval_format("fallback")
        gate_payload["fallback"] = gate_fallback
        if gate_fallback["gate_passed"]:
            chosen_fmt = "fallback"
        else:
            raise RuntimeError("Both primary and fallback prompt formats failed the format-compliance gate.")

    gate_payload["chosen_format"] = chosen_fmt
    out_dir = ensure_dir(RESULTS_DIR / model_tag)
    gate_path = out_dir / "gate.json"
    gate_path.write_text(json.dumps(gate_payload, indent=2), encoding="utf-8")
    logger.info("Smoke gate complete -> %s (chosen_format=%s)", gate_path, chosen_fmt)
    logger.info("Gate summary: %s", json.dumps(gate_payload, indent=2))
    return chosen_fmt, gate_payload


def run_dataset_extraction(
    model,
    tokenizer,
    model_tag: str,
    dataset_name: str,
    cfg: dict,
    prompt_format: str,
    resume: bool,
    logger,
) -> dict:
    """Run full forward extraction on mmlu or arc with memmap + resume support."""
    data_file = DATA_DIR / ("mmlu.jsonl" if dataset_name == "mmlu" else "arc_challenge.jsonl")
    records = sorted(read_jsonl(data_file), key=lambda x: x["qid"])
    n_rows = len(records)

    n_layers = int(model.config.num_hidden_layers)
    hidden_size = int(model.config.hidden_size)
    shape = (n_rows, n_layers + 1, hidden_size)
    save_dtype_str = cfg["hidden_save_dtype"]
    save_dtype = np.float16 if save_dtype_str == "float16" else np.float32
    max_tokens = int(cfg["max_prompt_tokens"])
    letter_ids = get_letter_token_ids(tokenizer, prompt_format)

    out_dir = ensure_dir(RESULTS_DIR / model_tag)
    hidden_path = out_dir / f"hidden_{dataset_name}.npy"
    done_path = out_dir / f"hidden_done_{dataset_name}.npy"
    rows_cache_path = out_dir / f"forward_{dataset_name}_partial.jsonl"
    forward_csv_path = out_dir / f"forward_{dataset_name}.csv"
    index_csv_path = out_dir / f"hidden_index_{dataset_name}.csv"

    if resume and hidden_path.exists() and done_path.exists():
        mm = open_memmap(hidden_path, mode="r+", dtype=save_dtype, shape=shape)
        done_mask = np.load(done_path)
        existing_rows: dict[str, dict] = {}
        if rows_cache_path.exists():
            for r in read_jsonl(rows_cache_path):
                existing_rows[r["qid"]] = r
        logger.info(
            "Resuming %s/%s: %d / %d rows already completed",
            model_tag,
            dataset_name,
            int(done_mask.sum()),
            n_rows,
        )
    else:
        mm = open_memmap(hidden_path, mode="w+", dtype=save_dtype, shape=shape)
        done_mask = np.zeros(n_rows, dtype=bool)
        existing_rows = {}
        if rows_cache_path.exists():
            rows_cache_path.unlink()

    t0 = time.perf_counter()
    new_rows_buffer: list[dict] = []
    for i, rec in enumerate(tqdm(records, desc=f"Extract {model_tag}/{dataset_name}")):
        if done_mask[i] and rec["qid"] in existing_rows:
            continue
        row, hs = run_single_question(model, tokenizer, rec, letter_ids, prompt_format, max_tokens)
        hs_cast = hs.astype(save_dtype)
        if np.isnan(hs_cast).any() or np.isinf(hs_cast).any():
            raise FloatingPointError(
                f"NaN/Inf detected in hidden states for {model_tag}/{dataset_name} row {i} ({rec['qid']}) with dtype={save_dtype_str}"
            )
        mm[i, :, :] = hs_cast
        done_mask[i] = True
        existing_rows[rec["qid"]] = row
        new_rows_buffer.append(row)

        if len(new_rows_buffer) >= 200:
            mm.flush()
            np.save(done_path, done_mask)
            with open(rows_cache_path, "a", encoding="utf-8") as f:
                for nr in new_rows_buffer:
                    f.write(json.dumps(nr, ensure_ascii=False) + "\n")
            new_rows_buffer.clear()

    if new_rows_buffer:
        mm.flush()
        np.save(done_path, done_mask)
        with open(rows_cache_path, "a", encoding="utf-8") as f:
            for nr in new_rows_buffer:
                f.write(json.dumps(nr, ensure_ascii=False) + "\n")
        new_rows_buffer.clear()

    del mm
    elapsed = time.perf_counter() - t0

    ordered_rows = [existing_rows[r["qid"]] for r in records]
    cols = [
        "qid",
        "dataset",
        "n_prompt_tokens",
        "logit_A",
        "logit_B",
        "logit_C",
        "logit_D",
        "prob_A",
        "prob_B",
        "prob_C",
        "prob_D",
        "pred_idx",
        "pred_letter",
        "answer_idx",
        "correct",
        "conf_token",
        "letter_mass",
        "top1_token",
        "top1_is_letter",
    ]
    fwd_df = pd.DataFrame(ordered_rows)[cols]
    fwd_df.to_csv(forward_csv_path, index=False)

    idx_df = pd.DataFrame({"row": np.arange(n_rows, dtype=int), "qid": [r["qid"] for r in records]})
    idx_df.to_csv(index_csv_path, index=False)

    # Remove partial cache only after clean completion
    if rows_cache_path.exists():
        rows_cache_path.unlink()
    if done_path.exists():
        done_path.unlink()

    summary = {
        "n_rows": n_rows,
        "hidden_shape": list(shape),
        "accuracy": float(fwd_df["correct"].mean()),
        "mean_letter_mass": float(fwd_df["letter_mass"].mean()),
        "min_letter_mass": float(fwd_df["letter_mass"].min()),
        "top1_is_letter_rate": float(fwd_df["top1_is_letter"].mean()),
        "max_n_prompt_tokens": int(fwd_df["n_prompt_tokens"].max()),
        "p99_n_prompt_tokens": float(np.percentile(fwd_df["n_prompt_tokens"], 99)),
        "elapsed_seconds": round(elapsed, 3),
    }
    logger.info("Finished %s/%s: %s", model_tag, dataset_name, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Forward pass extraction for MMLU and ARC.")
    parser.add_argument("--model", required=True, choices=["q15", "q15rand", "q05"])
    parser.add_argument("--dataset", required=True, choices=["mmlu", "arc", "all"])
    parser.add_argument("--smoke-dev", type=int, default=0, help="If >0, run smoke test + gate on N dev rows only")
    parser.add_argument("--resume", action="store_true", help="Resume from memmap + done mask")
    args = parser.parse_args()

    start_time = datetime.now(timezone.utc)
    logger, log_path = setup_logging(f"extract_{args.model}_{args.dataset}")
    cfg = load_config(CONFIG_PATH)
    seed_everything(cfg["seeds"]["global"])

    model, tokenizer = load_model_and_tokenizer(args.model, cfg, logger)

    # Log L2 norm of embed_tokens weight for random-init provenance
    emb_norm = float(torch.linalg.vector_norm(model.model.embed_tokens.weight.float()).item())
    logger.info("Model %s embed_tokens L2 norm: %.4f", args.model, emb_norm)

    if args.smoke_dev > 0:
        chosen_fmt, gate_payload = run_smoke_gate(model, tokenizer, args.model, cfg, args.smoke_dev, logger)
        end_time = datetime.now(timezone.utc)
        write_meta_json(
            RESULTS_DIR / args.model / "gate_meta.json",
            config=cfg,
            start_time=start_time,
            end_time=end_time,
            row_counts={"smoke_dev": args.smoke_dev},
            seeds=cfg["seeds"],
            extra={"embed_l2_norm": emb_norm, "chosen_format": chosen_fmt, "gate": gate_payload, "log_file": str(log_path)},
        )
        return

    prompt_format = cfg["prompt_format"]
    datasets_to_run = ["mmlu", "arc"] if args.dataset == "all" else [args.dataset]
    summaries = {}
    for ds_name in datasets_to_run:
        summaries[ds_name] = run_dataset_extraction(
            model, tokenizer, args.model, ds_name, cfg, prompt_format, args.resume, logger
        )

    end_time = datetime.now(timezone.utc)
    write_meta_json(
        RESULTS_DIR / args.model / f"extract_{args.dataset}_meta.json",
        config=cfg,
        start_time=start_time,
        end_time=end_time,
        row_counts={k: v["n_rows"] for k, v in summaries.items()},
        seeds=cfg["seeds"],
        extra={"embed_l2_norm": emb_norm, "prompt_format": prompt_format, "summaries": summaries, "log_file": str(log_path)},
    )


if __name__ == "__main__":
    main()
