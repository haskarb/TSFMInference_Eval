"""Command-line entry point for the benchmark harness.

Example:
    tsfm-bench --config configs/default.yaml --output-name t4_run
"""

from __future__ import annotations

import argparse
import logging
import sys

import polars as pl

from tsfm_bench.bench.runner import run_benchmark, write_results
from tsfm_bench.config import RunConfig

logger = logging.getLogger("tsfm_bench")


def _build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="tsfm-bench",
        description="Benchmark inference cost of time series foundation models.",
    )
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to the YAML run configuration.",
    )
    parser.add_argument(
        "--output-name",
        default="benchmark",
        help="Stem of the results Parquet file written under the config's output_dir.",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional subset of model names to benchmark (default: all).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (e.g. DEBUG, INFO, WARNING).",
    )
    return parser


def _filter_models(cfg: RunConfig, only: list[str] | None) -> RunConfig:
    """Return a config restricted to the named models.

    Args:
        cfg: The full run configuration.
        only: Model names to keep, or ``None`` to keep all.

    Returns:
        A possibly-narrowed run configuration.

    Raises:
        ValueError: If ``only`` names no known model.
    """
    if not only:
        return cfg
    wanted = set(only)
    kept = tuple(spec for spec in cfg.models if spec.name in wanted)
    if not kept:
        raise ValueError(
            f"No models matched {only}; available: {[s.name for s in cfg.models]}."
        )
    return RunConfig(
        models=kept,
        grid=cfg.grid,
        device=cfg.device,
        warmup=cfg.warmup,
        repeats=cfg.repeats,
        variance_threshold=cfg.variance_threshold,
        seed=cfg.seed,
        output_dir=cfg.output_dir,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark from command-line arguments.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (0 on success).
    """
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = _filter_models(RunConfig.from_yaml(args.config), args.only)
    frame = run_benchmark(cfg)
    path = write_results(frame, cfg.output_dir, args.output_name)

    with pl.Config(tbl_rows=-1, tbl_cols=-1):
        summary_cols = [
            "model",
            "context_length",
            "batch_size",
            "status",
            "latency_ms_mean",
            "throughput_series_per_s",
            "memory_peak_gib",
            "gpu_util_pct",
        ]
        # Only select columns that exist in the frame
        available_cols = [c for c in summary_cols if c in frame.columns]
        summary = frame.select(available_cols)
        print(summary)
    print(f"\nResults written to: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
