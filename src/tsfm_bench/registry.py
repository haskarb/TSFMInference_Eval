"""Model-key to adapter factory mapping.

Heavy, model-specific imports happen inside each factory (not at module import
time) so the harness loads even when an optional model dependency is missing.
Requesting an unregistered key raises a clear error listing valid keys.
"""

from __future__ import annotations

from collections.abc import Callable

from tsfm_bench.adapters.base import ForecastAdapter
from tsfm_bench.config import ModelSpec


def _build_dummy(spec: ModelSpec) -> ForecastAdapter:
    """Construct the weightless dummy adapter."""
    from tsfm_bench.adapters.dummy import DummyAdapter

    return DummyAdapter(spec)


def _build_chronos(spec: ModelSpec) -> ForecastAdapter:
    """Construct the Chronos adapter (imports chronos lazily)."""
    from tsfm_bench.adapters.chronos import ChronosAdapter

    return ChronosAdapter(spec)


def _build_timesfm(spec: ModelSpec) -> ForecastAdapter:
    """Construct the TimesFM adapter (imports timesfm lazily)."""
    from tsfm_bench.adapters.timesfm import TimesFMAdapter

    return TimesFMAdapter(spec)


def _build_toto(spec: ModelSpec) -> ForecastAdapter:
    """Construct the TOTO-2 adapter (imports toto2 lazily)."""
    from tsfm_bench.adapters.toto import TotoAdapter

    return TotoAdapter(spec)


def _build_sundial(spec: ModelSpec) -> ForecastAdapter:
    """Construct the Sundial adapter via sktime (imports lazily)."""
    from tsfm_bench.adapters.sundial_sktime import SundialSkTimeAdapter

    return SundialSkTimeAdapter(spec)


def _build_flowstate(spec: ModelSpec) -> ForecastAdapter:
    """Construct the Flowstate adapter (imports sktime lazily)."""
    from tsfm_bench.adapters.flowstate import FlowstateAdapter

    return FlowstateAdapter(spec)


_FACTORIES: dict[str, Callable[[ModelSpec], ForecastAdapter]] = {
    "dummy": _build_dummy,
    "chronos": _build_chronos,
    "timesfm": _build_timesfm,
    "toto": _build_toto,
    "sundial": _build_sundial,
    "flowstate": _build_flowstate,
}


def available_keys() -> tuple[str, ...]:
    """Return the registered adapter keys."""
    return tuple(_FACTORIES)


def build_adapter(spec: ModelSpec) -> ForecastAdapter:
    """Instantiate the adapter selected by ``spec.key``.

    Args:
        spec: The model specification.

    Returns:
        A constructed (but not yet loaded) adapter.

    Raises:
        KeyError: If ``spec.key`` is not registered.
    """
    try:
        factory = _FACTORIES[spec.key]
    except KeyError:
        raise KeyError(
            f"Unknown model key {spec.key!r}. Valid keys: {available_keys()}."
        ) from None
    return factory(spec)
