# tsfm-bench — Inference-cost benchmarking for Time Series Foundation Models

A standardized harness that measures the **inference cost** — latency, throughput,
peak GPU memory, and context-length/batch scaling — of time series foundation
models (TSFMs) under matched conditions. Accuracy leaderboards dominate the TSFM
literature; this project isolates and quantifies the inference-cost drivers those
papers omit.

**Models:** Chronos / Chronos-Bolt, TimesFM, Lag-Llama.
**Cost metrics use synthetic input** (only tensor shape drives latency/throughput/
memory), which removes any dataset dependency and cleanly isolates cost drivers.
An **optional accuracy sanity check** (MASE / sMAPE) runs on a small staged real
dataset to confirm the inference setup is faithful.

## Environment

This repo is developed in a locked-down environment where the public internet
(HuggingFace Hub, PyPI, GitHub) is **not reachable**; an internal Artifactory
PyPI mirror is used and model weights are **staged manually**.

- Runtime: the uv venv is seeded from the CUDA-enabled `py311` conda env with
  `--system-site-packages` so the working `torch 2.7+cu126` / CUDA stack is
  inherited rather than reinstalled.
- GPU: single NVIDIA Tesla T4 (15 GB). The default grid is sized accordingly and
  the runner records out-of-memory configs as `oom` instead of crashing.

### Setup

```bash
# from the repo root (tsfm/)
uv venv --python /opt/conda/envs/py311/bin/python --system-site-packages .venv
source .venv/bin/activate

# runtime deps that are safe to add on top of the inherited stack
uv pip install chronos-forecasting gluonts utilsforecast polars pyyaml tqdm
# dev tooling
uv pip install ruff mypy pytest pytest-mock
# jupyter (kept out of project deps by design)
uv pip install ipykernel ipywidgets

# install this package WITHOUT touching the torch stack
uv pip install -e . --no-deps

# sanity: CUDA must still be available
python -c "import torch; print(torch.cuda.is_available())"   # -> True
```

> **Important:** always install extra packages that depend on `torch`/`transformers`
> with `--no-deps` (or uninstall any `torch`, `transformers`, `huggingface-hub`,
> `accelerate` that get pulled into the venv). uv installs dependencies into the
> venv even when they already exist in system site-packages, and the newest
> `torch` build requires a CUDA driver newer than this host's (12.2), which
> silently disables the GPU.

## Staging model weights (required for live runs)

The Hub is blocked, so download these on a machine with internet and copy them
into the paths below (all are `.gitignore`d). Then run with `local_files_only`
loading, which the adapters use automatically.

| Model | Source (HuggingFace repo id) | Stage to |
|-------|------------------------------|----------|
| Chronos-Bolt Small | `amazon/chronos-bolt-small` | `models/chronos-bolt-small/` |
| Chronos-Bolt Base  | `amazon/chronos-bolt-base`  | `models/chronos-bolt-base/`  |
| TimesFM            | `google/timesfm-2.0-500m-pytorch` (or `timesfm-1.0-200m`) | `models/timesfm/` |
| Lag-Llama (weights)| `time-series-foundation-models/Lag-Llama` → `lag-llama.ckpt` | `models/lag-llama/lag-llama.ckpt` |
| Lag-Llama (source) | `github.com/time-series-foundation-models/lag-llama` | `third_party/lag_llama/` (so `third_party/lag_llama/lag_llama/` exists) |

For each HuggingFace snapshot, copy the full folder contents (config, tokenizer,
`*.safetensors`). TimesFM and Lag-Llama need their extra deps:

```bash
uv pip install timesfm --no-deps        # then add any missing pure-python deps it imports
uv pip install -e '.[lag-llama]' --no-deps   # lightning / wandb for the vendored source
```

*(Optional, accuracy check only)* stage a small Monash/M4 subset under `data/`.

## Running

```bash
# full sweep from the default config
tsfm-bench --config configs/default.yaml --output-name t4_run

# a subset of models
tsfm-bench --config configs/default.yaml --only Chronos-Bolt-Small TimesFM

# validate the whole pipeline with the weightless dummy model (no weights needed)
python -m tsfm_bench.cli --config configs/smoke.yaml --output-name smoke
```

Results are written as a tidy Parquet table to `results/`. Open
`notebooks/demo.ipynb` to render the comparative latency / throughput / memory /
scaling charts.

## Results schema

One row per `(model, context_length, batch_size, horizon)` with comprehensive inference-cost metrics:

### Status & Metadata
- `status`: `ok` / `oom` / `unsupported` / `skipped`
- `model`, `model_key`, `device`, `context_length`, `batch_size`, `horizon`

### Latency Metrics (milliseconds)
- `latency_ms_mean`, `std`, `p50`, `p95`, `p99`, `p999`, `max`
- `latency_ms_first_run` — warmup-phase latency; compared to mean to detect warm-up effects
- `latency_cv` — coefficient of variation; flags < 10% for proposal target

### Throughput
- `throughput_series_per_s` — batch_size / (mean_latency_sec)

### Memory Breakdown (GiB)
- `memory_initial_gib` — allocated before inference
- `memory_activation_gib` — peak - initial (transient tensor memory)
- `memory_peak_gib`, `memory_mean_gib` — total allocated
- `memory_per_batch_item_mib` — peak memory per series for linear scaling analysis

### GPU Utilization (when available)
- `gpu_util_pct` — GPU core utilization % (requires nvidia-ml-py)
- `gpu_mem_util_pct` — GPU memory utilization %
- `gpu_power_watts` — power draw (when available)

### Quality Checks
- `variance_ok` — run-to-run CV ≤ 10% threshold
- `first_run_anomaly` — true if first run > 50% slower than mean (indicates warm-up overhead)

## Development

```bash
ruff check . && ruff format --check .
mypy src
pytest
```

## Layout

```
src/tsfm_bench/
  config.py           # RunConfig / BenchGrid / ModelSpec + YAML loading
  registry.py         # model key -> adapter factory (lazy imports)
  adapters/           # base ABC + dummy / chronos / timesfm / lag_llama
  data/synthetic.py   # deterministic synthetic context batches
  bench/              # timing (CUDA events), memory, OOM-safe grid runner
  metrics/accuracy.py # MASE / sMAPE
  cli.py              # `tsfm-bench` entry point
configs/              # default.yaml, smoke.yaml
notebooks/demo.ipynb  # charts from results Parquet
tests/                # metrics, timing, synthetic, registry, config
```
