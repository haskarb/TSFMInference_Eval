"""Abstract adapter interface that all benchmarked models implement.

Each time series foundation model ships a different native API. Adapters wrap
those APIs behind a single :meth:`ForecastAdapter.forecast` call so the runner
can sweep every model identically. Concrete adapters live in sibling modules and
perform their heavy, model-specific imports lazily inside :meth:`load` so that a
missing optional dependency or unstaged checkpoint degrades to a clear error at
load time rather than an import-time crash for the whole harness.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch

from tsfm_bench.config import ModelSpec


class ForecastAdapter(ABC):
    """Uniform inference interface over a single forecasting model.

    Subclasses wrap one model family. The lifecycle is ``__init__`` (cheap,
    stores config only) -> :meth:`load` (constructs the model on a device) ->
    repeated :meth:`forecast` calls -> :meth:`unload` (frees GPU memory).

    Args:
        spec: The model specification driving construction and loading.
    """

    def __init__(self, spec: ModelSpec) -> None:
        """Store the spec; weights are loaded later in :meth:`load`.

        Args:
            spec: The model specification.
        """
        self.spec = spec
        self._device: torch.device | None = None

    @property
    def name(self) -> str:
        """Return the human-readable model label."""
        return self.spec.name

    @property
    def key(self) -> str:
        """Return the registry key of this adapter."""
        return self.spec.key

    @property
    def device(self) -> torch.device:
        """Return the device the model is loaded on.

        Raises:
            RuntimeError: If accessed before :meth:`load`.
        """
        if self._device is None:
            raise RuntimeError(f"Adapter {self.name!r} accessed before load().")
        return self._device

    @property
    @abstractmethod
    def max_context(self) -> int:
        """Return the maximum context length the model supports."""

    @abstractmethod
    def load(self, device: torch.device) -> None:
        """Load model weights onto ``device``.

        Args:
            device: Target torch device.

        Raises:
            FileNotFoundError: If staged weights are missing.
            ImportError: If an optional dependency is unavailable.
        """

    def prepare(self, context_length: int, batch_size: int, horizon: int) -> None:
        """Build any shape-specific state before a timed measurement.

        Called once per grid point, outside the timed region, so that costs like
        constructing a shape-bound predictor are excluded from latency. The base
        implementation is a no-op; adapters that must rebuild state per shape
        (e.g. GluonTS-based models) override this.

        Args:
            context_length: Context size for the upcoming measurements.
            batch_size: Batch size for the upcoming measurements.
            horizon: Forecast horizon for the upcoming measurements.
        """
        return None

    @abstractmethod
    def forecast(self, batch: torch.Tensor, horizon: int) -> np.ndarray:
        """Produce point forecasts for a batch of context windows.

        Args:
            batch: Float tensor of shape ``(batch_size, context_length)`` on the
                adapter's device holding the historical context per series.
            horizon: Number of future timesteps to predict.

        Returns:
            Array of shape ``(batch_size, horizon)`` with point (median)
            forecasts.
        """

    def unload(self) -> None:
        """Release the model and free cached GPU memory."""
        self._device = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _resolve_dtype(self) -> torch.dtype:
        """Map the spec's dtype name to a concrete torch dtype.

        Returns:
            The resolved torch dtype (defaults to ``float32`` if unknown).
        """
        return getattr(torch, self.spec.dtype, torch.float32)
