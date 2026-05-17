"""
Synthetic NUMA memory latency dataset generator.

Produces a 15,000-sample dataset with 9 features that model realistic NUMA
profiling traces: thread/memory node placement, access pattern, thread count,
read/write ratio, working-set size, cache miss rate, latency (ns) and
bandwidth (MB/s). Adapted from the project's existing mock generator.
"""

import os
import argparse
import numpy as np
import pandas as pd


def generate_numa_dataset(num_samples: int = 15000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    np.random.seed(seed)

    thread_node = rng.choice([0, 1], size=num_samples)
    memory_node = rng.choice([0, 1], size=num_samples)
    access_pattern = rng.choice(
        ['Sequential', 'Random', 'Strided'], size=num_samples
    )
    num_threads = rng.integers(1, 65, size=num_samples)
    read_write_ratio = rng.uniform(0.0, 1.0, size=num_samples)
    data_size_mb = rng.integers(1, 1025, size=num_samples)

    is_local = thread_node == memory_node

    base_miss = np.where(
        access_pattern == 'Random', 0.6,
        np.where(access_pattern == 'Strided', 0.4, 0.1),
    )
    size_penalty = np.log1p(data_size_mb) / np.log1p(1024) * 0.3
    cache_miss_rate = np.clip(
        base_miss + size_penalty + rng.normal(0, 0.05, num_samples), 0, 1
    )

    base_latency = np.where(is_local, 80.0, 130.0)
    contention_penalty = num_threads * 0.5
    miss_penalty = cache_miss_rate * 50.0
    latency_ns = (
        base_latency + contention_penalty + miss_penalty
        + rng.normal(0, 5.0, num_samples)
    )

    ideal_bw = 40000 * num_threads / 64.0
    bw_efficiency = np.where(
        access_pattern == 'Sequential', 0.8,
        np.where(access_pattern == 'Strided', 0.5, 0.2),
    )
    bw_efficiency = np.where(~is_local, bw_efficiency * 0.6, bw_efficiency)
    bandwidth_mbps = ideal_bw * bw_efficiency + rng.normal(0, 100, num_samples)
    bandwidth_mbps = np.clip(bandwidth_mbps, 100, 80000)

    df = pd.DataFrame({
        'thread_node': thread_node,
        'memory_node': memory_node,
        'access_pattern': access_pattern,
        'num_threads': num_threads,
        'read_write_ratio': read_write_ratio,
        'data_size_mb': data_size_mb,
        'cache_miss_rate': cache_miss_rate,
        'latency_ns': latency_ns,
        'bandwidth_MBps': bandwidth_mbps,
    })
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-samples', type=int, default=15000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument(
        '--output',
        type=str,
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'data', 'numa_latency_measurements.csv',
        ),
    )
    args = parser.parse_args()

    print(f"Generating NUMA latency dataset ({args.num_samples} samples)...")
    df = generate_numa_dataset(num_samples=args.num_samples, seed=args.seed)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Saved → {args.output}")
    print("\nShape:", df.shape)
    print("\nDtypes:")
    print(df.dtypes)
    print("\nHead:")
    print(df.head())
    print("\nDescribe:")
    print(df.describe().round(3))


if __name__ == '__main__':
    main()
