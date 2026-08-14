#!/bin/bash
# Benchmark runner using Python 3.11 with Chronos-2, TimesFM, Sundial

set -e

PYTHON=/usr/cosmos/tools/uv/python/cpython-3.11.12-linux-x86_64-gnu/bin/python3.11
CONFIG=${1:-configs/chronos2_bench.yaml}

echo "========================================"
echo "Time Series Forecasting Model Benchmark"
echo "========================================"
echo "Python: $($PYTHON --version)"
echo "Config: $CONFIG"
echo ""

# Run benchmark
$PYTHON << 'EOFPYTHON'
import sys
sys.path.insert(0, 'src')

from tsfm_bench.config import RunConfig
from tsfm_bench.bench.runner import run_benchmark
import logging

logging.basicConfig(level=logging.INFO)

config = RunConfig.from_yaml('configs/chronos2_bench.yaml')
print(f"Config loaded: {len(config.models)} models, {config.grid.n_configs()} total configs")
print()

for model_spec in config.models:
    print(f"  • {model_spec.name} ({model_spec.key})")

print()
print("Starting benchmark...")
print()

results = run_benchmark(config)
print(f"\nBenchmark complete: {len(results)} rows")
EOFPYTHON

echo ""
echo "========================================"
echo "Benchmark finished!"
echo "Results saved to: results/"
echo "========================================"
