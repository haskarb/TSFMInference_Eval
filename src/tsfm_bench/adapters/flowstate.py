"""Adapter for Flowstate forecaster via sktime.forecasting.flowstate."""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd
import torch

from tsfm_bench.adapters.base import ForecastAdapter
from tsfm_bench.config import ModelSpec

logger = logging.getLogger(__name__)


class FlowstateAdapter(ForecastAdapter):
    """Adapter for Flowstate via sktime's FlowStateForecaster wrapper.

    Flowstate is a transformer-based time series model from IBM.
    sktime wraps it with a standard sklearn-like fit/predict interface.
    """

    def __init__(self, spec: ModelSpec):
        """Initialize the adapter.

        Args:
            spec: Model specification with key='flowstate'.
        """
        super().__init__(spec)
        self._forecaster = None

    @property
    def max_context(self) -> int:
        """Maximum context length (lookback window) supported by Flowstate."""
        # Flowstate is fairly flexible; documentation suggests 512-2048 typical
        return 8192

    def load(self, device: str | torch.device) -> None:
        """Load Flowstate forecaster via sktime.

        Args:
            device: Device (ignored for sktime models, typically CPU).

        Raises:
            ImportError: If sktime or granite-tsfm not available.
        """
        try:
            from sktime.forecasting.flowstate import FlowStateForecaster
        except ImportError:
            raise ImportError(
                "sktime and granite-tsfm required for Flowstate. "
                "Install with: pip install sktime>=1.1.0 granite-tsfm>=0.3.5"
            ) from None

        try:
            self._forecaster = FlowStateForecaster()
            logger.info("Loaded FlowStateForecaster from sktime")
        except Exception as e:
            logger.error(f"Failed to load FlowStateForecaster: {e}")
            raise

    def unload(self) -> None:
        """Release forecaster resources."""
        if self._forecaster is not None:
            del self._forecaster
            self._forecaster = None

    def prepare(
        self, context_length: int, batch_size: int, horizon: int
    ) -> None:
        """Prepare forecaster for a specific shape.

        Args:
            context_length: Lookback window size (timesteps).
            batch_size: Number of series in a batch.
            horizon: Forecast horizon (timesteps ahead).
        """
        if context_length > self.max_context:
            raise ValueError(
                f"Context {context_length} exceeds Flowstate max {self.max_context}"
            )

    def forecast(self, batch: torch.Tensor, horizon: int) -> np.ndarray:
        """Generate forecast using Flowstate.

        sktime expects pandas Series/DataFrames with time index.
        We convert batch to individual series and forecast each.

        Args:
            batch: Input tensor shape (batch_size, context_length).
            horizon: Forecast horizon in timesteps.

        Returns:
            Forecast array shape (batch_size, horizon).

        Raises:
            OSError: If HuggingFace model cannot be downloaded (no internet).
        """
        if batch.dim() != 2:
            raise ValueError(f"Expected 2D batch, got shape {batch.shape}")

        batch_size, context_length = batch.shape
        batch_np = batch.cpu().numpy()

        forecasts = []

        for i in range(batch_size):
            series = batch_np[i, :]  # (context_length,)

            # Convert to pandas Series with RangeIndex for sktime
            y = pd.Series(series, index=pd.RangeIndex(len(series)))

            try:
                # Fit and predict in one go
                # fh specifies forecast horizons: 1, 2, ..., horizon
                self._forecaster.fit(y)
                y_pred = self._forecaster.predict(
                    fh=list(range(1, horizon + 1))
                )
                forecasts.append(y_pred.values)
            except OSError as e:
                if "couldn't connect" in str(e).lower() or "huggingface" in str(e).lower():
                    # Network error downloading Flowstate weights
                    logger.error(f"Cannot load Flowstate weights (offline mode): {e}")
                    raise
                else:
                    logger.error(f"Forecast failed for series {i}: {e}")
                    forecasts.append(np.zeros(horizon))
            except Exception as e:
                logger.error(f"Forecast failed for series {i}: {e}")
                # Return zeros on failure to allow benchmark to continue
                forecasts.append(np.zeros(horizon))

        # Stack forecasts: (batch_size, horizon)
        result = np.array(forecasts, dtype=np.float32)
        return result
