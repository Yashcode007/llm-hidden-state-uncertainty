# CHECK 1 — Environment and Scaffold

| # | Check | Status | Evidence / Values |
|---|---|---|---|
| 1 | `torch.cuda.is_available()` & GPU | **PASS** | `True`; `NVIDIA GeForce RTX 4050 Laptop GPU`, `6.0 GB` VRAM, `bf16: True` |
| 2 | Package versions match `requirements.lock.txt` | **PASS** | `torch==2.6.0+cu124`, `transformers==5.24.1`, `datasets==5.2.0`, `scikit-learn==1.9.1` |
| 3 | `configs/config.yaml` matches README 10.1 | **PASS** | Unified diff has `0` diff lines |
| 4 | Folder layout matches README 10.0 | **PASS** | All required dirs/files present (`src/`, `tests/`, `splits/`, `data/`, `results/{q05,q15,q15rand}/`, `figures/`, `tables/`, `examples/`, `logs/`, `configs/`) |
| 5 | `.gitignore` exclusions | **PASS** | Excludes `.venv/`, `data/`, `results/**/*.npy`, `*.zip`, `__pycache__/`, `hf_cache/` |
| 6 | `q15` test generation & peak VRAM | **PASS** | Output `"4"`, peak VRAM `2.886 GB` (`env_report.txt`) |
| 7 | Free disk space >= 15 GB | **PASS** | `86.17 GB` free (`88.89 GB` at Phase 1 check) |
| 8 | Prompt builders & system message | **PASS** | Both MC and verbal prompts contain `<|im_start|>system\nYou are a helpful assistant.`, end with `<|im_start|>assistant\n`, and omit Qwen default system text |
