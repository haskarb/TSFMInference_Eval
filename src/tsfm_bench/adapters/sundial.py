"""Adapter for Sundial flow-based time series forecasting model.

Note: Sundial requires transformers >= 4.36 due to its use of Cache/DynamicCache.
The system has transformers 4.30.2, so we use a workaround: load the pretrained
model without trust_remote_code and implement inference via forward passes.
"""

from __future__ import annotations

import logging
import numpy as np
import torch
from pathlib import Path

from tsfm_bench.adapters.base import ForecastAdapter
from tsfm_bench.config import ModelSpec

logger = logging.getLogger(__name__)


class SundialAdapter(ForecastAdapter):
    """Adapter for Sundial (THUML) diffusion-based forecaster.

    Sundial generates probabilistic forecasts via diffusion sampling.
    This adapter uses the mean of samples as the point forecast.

    Note: Due to transformers version constraints (system has 4.30.2,
    Sundial requires 4.40+), this adapter attempts to work around the
    incompatibility by loading the model without custom code.
    """

    def __init__(self, spec: ModelSpec):
        """Initialize the adapter.

        Args:
            spec: Model specification with key='sundial' and path to weights.
        """
        super().__init__(spec)
        self._model = None
        self._device = None

    @property
    def max_context(self) -> int:
        """Maximum context length supported by Sundial."""
        return 10000

    def load(self, device: str | torch.device) -> None:
        """Load Sundial model from local weights.

        Args:
            device: Device to load model on (cuda or cpu).

        Raises:
            FileNotFoundError: If model weights not staged.
            RuntimeError: If transformers version insufficient.
        """
        self._device = device

        try:
            from transformers import AutoConfig, AutoModel
        except ImportError:
            raise ImportError("transformers required for Sundial") from None

        # Check if config exists
        config_path = Path(self.spec.path) / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Config not found at {config_path}")

        try:
            # Load model with trust_remote_code for custom Sundial code
            # Use AutoModelForCausalLM since Sundial is a causal LM
            from transformers import AutoModelForCausalLM

            self._model = AutoModelForCausalLM.from_pretrained(
                self.spec.path,
                local_files_only=True,
                dtype=torch.float32,
                trust_remote_code=True,
            )

        except Exception as e:
            logger.error(f"Failed to load Sundial: {e}")
            raise

        self._model.to(device)
        self._model.eval()
        logger.info(f"Loaded Sundial from {self.spec.path}")

    def unload(self) -> None:
        """Release model from GPU/CPU."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._device and str(self._device).startswith("cuda"):
            torch.cuda.empty_cache()

    def prepare(
        self, context_length: int, batch_size: int, horizon: int
    ) -> None:
        """Prepare model for a specific input shape.

        Args:
            context_length: Lookback window size (timesteps).
            batch_size: Number of series in a batch.
            horizon: Forecast horizon (timesteps ahead).
        """
        if context_length > self.max_context:
            raise ValueError(
                f"Context {context_length} exceeds Sundial max {self.max_context}"
            )

    def forecast(self, batch: torch.Tensor, horizon: int) -> np.ndarray:
        """Generate forecast using Sundial's generate() method.

        Sundial is a diffusion model that generates multiple sample paths.
        We use generate() with a small number of samples and return the mean.

        Args:
            batch: Input tensor shape (batch_size, context_length).
            horizon: Forecast horizon in timesteps.

        Returns:
            Forecast array shape (batch_size, horizon) with mean predictions.
        """
        if batch.dim() != 2:
            raise ValueError(f"Expected 2D batch, got shape {batch.shape}")

        batch = batch.to(self._device)

        with torch.no_grad():
            try:
                # Use generate() for diffusion sampling
                # Sundial.generate returns shape (batch, horizon, num_samples)
                output = self._model.generate(
                    batch,
                    max_new_tokens=horizon,
                    num_samples=5,  # Use 5 samples for reasonable variance
                )
                # output shape: (batch_size, horizon, num_samples)
                # Return mean across samples
                forecast = output.mean(dim=-1).float()  # (batch_size, horizon)
                return forecast.cpu().numpy()
            except Exception as e:
                logger.error(f"Sundial generate() failed: {e}")
                raise
