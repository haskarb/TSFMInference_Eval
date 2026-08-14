"""Configuration dataclasses and YAML loading for the benchmark harness.

The configuration is split into three concerns:

* :class:`ModelSpec` - how to construct and load one model adapter.
* :class:`BenchGrid` - the cartesian sweep of inference shapes to measure.
* :class:`RunConfig` - the top-level object binding models, grid, and run-wide
  knobs (device, warmup/repeat counts, output location).

Example:
    >>> cfg = RunConfig.from_yaml("configs/default.yaml")
    >>> cfg.grid.n_configs()  # number of (context, batch, horizon) points
    27
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelSpec:
    """Specification for a single model adapter to benchmark.

    Args:
        key: Registry key selecting the adapter implementation (e.g. ``"chronos"``).
        name: Human-readable label used in results and charts.
        path: Local filesystem path to staged weights, or ``None`` for adapters
            (such as the built-in dummy) that need no weights.
        dtype: Torch dtype name to load the model in (e.g. ``"bfloat16"``).
        extra: Adapter-specific keyword arguments passed through at construction.
    """

    key: str
    name: str
    path: str | None = None
    dtype: str = "float32"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchGrid:
    """Cartesian grid of inference shapes to sweep.

    Args:
        context_lengths: Input context sizes (timesteps) to test.
        batch_sizes: Number of independent series per forward pass.
        horizons: Forecast horizons (timesteps ahead) to test.
    """

    context_lengths: tuple[int, ...]
    batch_sizes: tuple[int, ...]
    horizons: tuple[int, ...]

    def n_configs(self) -> int:
        """Return the number of distinct (context, batch, horizon) points."""
        return len(self.context_lengths) * len(self.batch_sizes) * len(self.horizons)

    def iter_configs(self) -> list[tuple[int, int, int]]:
        """Return all (context_length, batch_size, horizon) combinations."""
        return list(
            itertools.product(self.context_lengths, self.batch_sizes, self.horizons)
        )


@dataclass(frozen=True)
class RunConfig:
    """Top-level benchmark run configuration.

    Args:
        models: Model specifications to benchmark.
        grid: The inference-shape sweep applied to every model.
        device: Torch device string (``"cuda"``, ``"cpu"``, or ``"auto"``).
        warmup: Number of untimed warmup iterations per config.
        repeats: Number of timed iterations per config.
        variance_threshold: Max acceptable coefficient of variation (std/mean)
            for latency before a config is flagged; the proposal targets < 0.10.
        seed: Seed for deterministic synthetic input generation.
        output_dir: Directory where result Parquet files are written.
    """

    models: tuple[ModelSpec, ...]
    grid: BenchGrid
    device: str = "auto"
    warmup: int = 3
    repeats: int = 20
    variance_threshold: float = 0.10
    seed: int = 0
    output_dir: str = "results"

    @classmethod
    def from_yaml(cls, path: str | Path) -> RunConfig:
        """Load a :class:`RunConfig` from a YAML file.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            The parsed run configuration.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            KeyError: If required keys (``models``, ``grid``) are missing.
        """
        config_path = Path(path)
        with config_path.open("r", encoding="utf-8") as handle:
            raw: dict[str, Any] = yaml.safe_load(handle)

        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RunConfig:
        """Build a :class:`RunConfig` from a plain dictionary.

        Args:
            raw: Mapping with ``models`` and ``grid`` sections plus optional
                run-wide keys.

        Returns:
            The constructed run configuration.

        Raises:
            KeyError: If ``models`` or ``grid`` are absent.
        """
        models = tuple(
            ModelSpec(
                key=entry["key"],
                name=entry.get("name", entry["key"]),
                path=entry.get("path"),
                dtype=entry.get("dtype", "float32"),
                extra=entry.get("extra", {}),
            )
            for entry in raw["models"]
        )
        grid_raw = raw["grid"]
        grid = BenchGrid(
            context_lengths=tuple(grid_raw["context_lengths"]),
            batch_sizes=tuple(grid_raw["batch_sizes"]),
            horizons=tuple(grid_raw["horizons"]),
        )
        return cls(
            models=models,
            grid=grid,
            device=raw.get("device", "auto"),
            warmup=raw.get("warmup", 3),
            repeats=raw.get("repeats", 20),
            variance_threshold=raw.get("variance_threshold", 0.10),
            seed=raw.get("seed", 0),
            output_dir=raw.get("output_dir", "results"),
        )
