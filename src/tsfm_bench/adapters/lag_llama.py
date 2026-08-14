"""Adapter for Lag-Llama (decoder-only probabilistic forecaster on GluonTS).

Lag-Llama has no PyPI release and public GitHub is blocked here, so its source
is vendored under ``third_party/lag_llama`` (added to ``sys.path`` on demand) and
its checkpoint staged locally. The estimator bakes context/horizon/batch into a
GluonTS predictor, so the predictor is (re)built per grid shape inside
:meth:`prepare`, outside the timed region. The median of the sample paths is
returned as the point forecast.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from tsfm_bench.adapters.base import ForecastAdapter
from tsfm_bench.config import ModelSpec

_DEFAULT_MAX_CONTEXT = 1024
_VENDOR_DIR = Path(__file__).resolve().parents[3] / "third_party" / "lag_llama"


class LagLlamaAdapter(ForecastAdapter):
    """Benchmark adapter wrapping a vendored Lag-Llama GluonTS predictor."""

    def __init__(self, spec: ModelSpec) -> None:
        """Initialize with a model spec; predictors are built lazily in prepare.

        Args:
            spec: The model specification.
        """
        super().__init__(spec)
        self._predictor: object | None = None
        self._estimator_args: dict[str, object] = {}
        self._built_shape: tuple[int, int, int] | None = None
        self._num_samples = int(spec.extra.get("num_samples", 100))

    @property
    def max_context(self) -> int:
        """Return the model's context capacity (override- or default-driven)."""
        override = self.spec.extra.get("max_context")
        return int(override) if override is not None else _DEFAULT_MAX_CONTEXT

    def load(self, device: torch.device) -> None:
        """Locate the vendored source and checkpoint, and record the device.

        Args:
            device: Target torch device.

        Raises:
            FileNotFoundError: If the checkpoint or vendored source is missing.
            ImportError: If Lag-Llama's dependencies are unavailable.
        """
        if self.spec.path is None or not Path(self.spec.path).exists():
            raise FileNotFoundError(
                f"Lag-Llama checkpoint not found at {self.spec.path!r}. See README "
                f"for staging instructions."
            )
        if not (_VENDOR_DIR / "lag_llama").exists():
            raise FileNotFoundError(
                f"Vendored Lag-Llama source not found at {_VENDOR_DIR}. Clone the "
                f"repo there (see README)."
            )
        if str(_VENDOR_DIR) not in sys.path:
            sys.path.insert(0, str(_VENDOR_DIR))

        checkpoint = torch.load(self.spec.path, map_location=device, weights_only=False)
        self._estimator_args = checkpoint["hyper_parameters"]["model_kwargs"]
        self._device = device

    def prepare(self, context_length: int, batch_size: int, horizon: int) -> None:
        """Build a Lag-Llama predictor bound to this grid shape.

        Args:
            context_length: Context size for the upcoming measurements.
            batch_size: Batch size for the upcoming measurements.
            horizon: Forecast horizon for the upcoming measurements.
        """
        shape = (context_length, batch_size, horizon)
        if shape == self._built_shape:
            return
        from lag_llama.gluon.estimator import LagLlamaEstimator

        args = self._estimator_args
        estimator = LagLlamaEstimator(
            ckpt_path=self.spec.path,
            prediction_length=horizon,
            context_length=context_length,
            input_size=args["input_size"],
            n_layer=args["n_layer"],
            n_embd_per_head=args["n_embd_per_head"],
            n_head=args["n_head"],
            scaling=args["scaling"],
            time_feat=args["time_feat"],
            batch_size=batch_size,
            num_parallel_samples=self._num_samples,
            device=self.device,
        )
        transformation = estimator.create_transformation()
        lightning_module = estimator.create_lightning_module()
        self._predictor = estimator.create_predictor(transformation, lightning_module)
        self._built_shape = shape

    def forecast(self, batch: torch.Tensor, horizon: int) -> np.ndarray:
        """Forecast the median sample path for each series in the batch.

        Args:
            batch: Context tensor of shape ``(batch_size, context_length)``.
            horizon: Number of future timesteps to predict.

        Returns:
            Array of shape ``(batch_size, horizon)`` with median forecasts.
        """
        from gluonts.dataset.common import ListDataset

        assert self._predictor is not None
        series = batch.float().cpu().numpy()
        dataset = ListDataset(
            [{"start": "2020-01-01", "target": row} for row in series],
            freq="D",
        )
        forecasts = list(
            self._predictor.predict(dataset, num_samples=self._num_samples)
        )
        medians = [np.median(fc.samples, axis=0)[:horizon] for fc in forecasts]
        return np.stack(medians, axis=0)

    def unload(self) -> None:
        """Release the predictor and free GPU memory."""
        self._predictor = None
        self._built_shape = None
        super().unload()
