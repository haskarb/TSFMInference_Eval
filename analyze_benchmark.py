"""Analyze and compare benchmark results across models."""

import sys
sys.path.insert(0, 'src')

import polars as pl
from pathlib import Path

def load_results(path: str) -> pl.DataFrame:
    """Load parquet results file."""
    return pl.read_parquet(path)

def analyze(df: pl.DataFrame):
    """Print comprehensive analysis."""
    print("\n" + "="*80)
    print("BENCHMARK RESULTS ANALYSIS")
    print("="*80)

    # Summary by model
    print("\n📊 SUMMARY BY MODEL")
    print("-" * 80)

    for model in df['model'].unique():
        model_df = df.filter(pl.col('model') == model)
        ok_count = len(model_df.filter(pl.col('status') == 'ok'))
        total_count = len(model_df)

        print(f"\n{model}:")
        print(f"  Configs: {ok_count}/{total_count} successful")

        if ok_count > 0:
            ok_df = model_df.filter(pl.col('status') == 'ok')

            # Latency stats
            latency = ok_df['latency_ms_mean']
            print(f"  Latency (ms): min={latency.min():.1f}, max={latency.max():.1f}, median={latency.median():.1f}")

            # Memory stats
            memory = ok_df['memory_peak_gib']
            print(f"  Memory (GiB): min={memory.min():.2f}, max={memory.max():.2f}, median={memory.median():.2f}")

            # Throughput stats
            throughput = ok_df['throughput_series_per_s']
            print(f"  Throughput (series/s): min={throughput.min():.1f}, max={throughput.max():.1f}, median={throughput.median():.1f}")

    # Performance across dimensions
    print("\n\n📈 LATENCY BY CONTEXT LENGTH")
    print("-" * 80)

    for context in sorted(df['context_length'].unique()):
        subset = df.filter((pl.col('context_length') == context) & (pl.col('status') == 'ok'))
        if len(subset) > 0:
            latency = subset.group_by('model').agg(
                pl.col('latency_ms_mean').mean().alias('mean_latency_ms')
            ).sort('mean_latency_ms')

            print(f"\nContext={context}:")
            for row in latency.iter_rows(named=True):
                print(f"  {row['model']:15} {row['mean_latency_ms']:10.1f} ms")

    # Batch size scaling
    print("\n\n📊 THROUGHPUT BY BATCH SIZE")
    print("-" * 80)

    for batch in sorted(df['batch_size'].unique()):
        subset = df.filter((pl.col('batch_size') == batch) & (pl.col('status') == 'ok'))
        if len(subset) > 0:
            throughput = subset.group_by('model').agg(
                pl.col('throughput_series_per_s').mean().alias('mean_throughput')
            ).sort('mean_throughput', descending=True)

            print(f"\nBatch={batch}:")
            for row in throughput.iter_rows(named=True):
                print(f"  {row['model']:15} {row['mean_throughput']:10.1f} series/s")

    # Memory scaling
    print("\n\n💾 MEMORY BY BATCH SIZE")
    print("-" * 80)

    for batch in sorted(df['batch_size'].unique()):
        subset = df.filter((pl.col('batch_size') == batch) & (pl.col('status') == 'ok'))
        if len(subset) > 0:
            memory = subset.group_by('model').agg(
                pl.col('memory_peak_gib').mean().alias('mean_memory')
            ).sort('mean_memory')

            print(f"\nBatch={batch}:")
            for row in memory.iter_rows(named=True):
                print(f"  {row['model']:15} {row['mean_memory']:10.2f} GiB")

    # Quality metrics
    print("\n\n✅ QUALITY METRICS")
    print("-" * 80)

    for model in df['model'].unique():
        model_df = df.filter(pl.col('model') == model)
        ok_df = model_df.filter(pl.col('status') == 'ok')

        if len(ok_df) > 0:
            variance_ok = (ok_df['variance_ok'].sum() / len(ok_df) * 100)
            no_anomaly = ((~ok_df['first_run_anomaly']).sum() / len(ok_df) * 100)

            print(f"\n{model}:")
            print(f"  Variance OK (CV<0.10): {variance_ok:.1f}%")
            print(f"  No first-run anomaly: {no_anomaly:.1f}%")

    print("\n" + "="*80 + "\n")

if __name__ == '__main__':
    # Find latest parquet file
    results_dir = Path('results')
    parquet_files = list(results_dir.glob('*.parquet'))

    if not parquet_files:
        print("No parquet files found in results/")
        sys.exit(1)

    # Get most recent file
    latest = max(parquet_files, key=lambda p: p.stat().st_mtime)
    print(f"Loading {latest.name}...")

    df = load_results(str(latest))
    print(f"Loaded {len(df)} rows")

    analyze(df)
