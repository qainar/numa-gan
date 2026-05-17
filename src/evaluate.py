"""
Evaluation metrics for generated synthetic NUMA data.

Computes:
  * per-feature MAE between real-vs-generated mean and std of each column
  * per-feature Wasserstein-1 distance
  * Frobenius distance between real / generated Pearson correlation matrices
  * Train-on-Synthetic-Test-on-Real (TSTR): RandomForest predicts latency_ns
    from the other features. Report R^2 on the real test set.

All metrics are written to results/evaluation_metrics.json.
"""

from __future__ import annotations

import os
import json
import pickle
import argparse
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #

def _load_real() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_pickle(os.path.join(PROJECT_ROOT, 'data', 'train_data.pkl'))
    test = pd.read_pickle(os.path.join(PROJECT_ROOT, 'data', 'test_data.pkl'))
    return train, test


def _samples_as_df(path: str, columns: list[str]) -> pd.DataFrame:
    arr = np.load(path)
    return pd.DataFrame(arr, columns=columns)


def _per_feature_metrics(real: pd.DataFrame,
                         fake: pd.DataFrame) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for col in real.columns:
        r = real[col].values.astype(float)
        f = fake[col].values.astype(float)
        out[col] = {
            'mae_mean': float(abs(r.mean() - f.mean())),
            'mae_std': float(abs(r.std() - f.std())),
            'wasserstein_1': float(wasserstein_distance(r, f)),
            'real_mean': float(r.mean()),
            'gen_mean': float(f.mean()),
            'real_std': float(r.std()),
            'gen_std': float(f.std()),
        }
    return out


def _correlation_metrics(real: pd.DataFrame,
                         fake: pd.DataFrame) -> dict[str, float]:
    cr = real.corr().values
    cf = fake.corr().values
    frob = float(np.linalg.norm(cr - cf, ord='fro'))
    mean_abs = float(np.mean(np.abs(cr - cf)))
    return {'frobenius': frob, 'mean_abs_difference': mean_abs}


def _tstr(fake: pd.DataFrame,
          test_real: pd.DataFrame,
          target: str = 'latency_ns',
          seed: int = 42) -> dict[str, float]:
    if target not in fake.columns:
        return {'r2_test_real': float('nan')}
    y_train = fake[target].values
    X_train = fake.drop(columns=[target]).values
    y_test = test_real[target].values
    X_test = test_real.drop(columns=[target]).values

    rf = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1)
    rf.fit(X_train, y_train)
    pred = rf.predict(X_test)
    return {'r2_test_real': float(r2_score(y_test, pred))}


def _trtr_baseline(train_real: pd.DataFrame,
                   test_real: pd.DataFrame,
                   target: str = 'latency_ns',
                   seed: int = 42) -> dict[str, float]:
    """Reference upper bound: train on real, test on real."""
    y_train = train_real[target].values
    X_train = train_real.drop(columns=[target]).values
    y_test = test_real[target].values
    X_test = test_real.drop(columns=[target]).values
    rf = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1)
    rf.fit(X_train, y_train)
    pred = rf.predict(X_test)
    return {'r2_test_real': float(r2_score(y_test, pred))}


# --------------------------------------------------------------------------- #
# Top-level                                                                   #
# --------------------------------------------------------------------------- #

def evaluate(gan_samples_path: str,
             wgan_samples_path: str,
             out_path: str) -> dict:
    train_real, test_real = _load_real()
    columns = list(train_real.columns)

    gan_fake = _samples_as_df(gan_samples_path, columns)
    wgan_fake = _samples_as_df(wgan_samples_path, columns)

    metrics: dict = {
        'real_summary': {
            'train_rows': int(train_real.shape[0]),
            'test_rows': int(test_real.shape[0]),
            'feature_dim': int(train_real.shape[1]),
            'columns': columns,
        },
        'baseline_trtr': _trtr_baseline(train_real, test_real),
        'gan': {
            'samples_path': gan_samples_path,
            'per_feature': _per_feature_metrics(train_real, gan_fake),
            'correlation': _correlation_metrics(train_real, gan_fake),
            'tstr': _tstr(gan_fake, test_real),
        },
        'wgan_gp': {
            'samples_path': wgan_samples_path,
            'per_feature': _per_feature_metrics(train_real, wgan_fake),
            'correlation': _correlation_metrics(train_real, wgan_fake),
            'tstr': _tstr(wgan_fake, test_real),
        },
    }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    _print_summary(metrics)
    print(f"\nSaved → {out_path}")
    return metrics


def _print_summary(m: dict) -> None:
    print("\n" + "=" * 72)
    print(f"{'Feature':<26}{'W1 (GAN)':>12}{'W1 (WGAN-GP)':>16}"
          f"{'|Δμ| GAN':>10}{'|Δμ| WGAN':>11}")
    print("-" * 72)
    for col, ginfo in m['gan']['per_feature'].items():
        winfo = m['wgan_gp']['per_feature'][col]
        print(f"{col:<26}{ginfo['wasserstein_1']:>12.4f}"
              f"{winfo['wasserstein_1']:>16.4f}"
              f"{ginfo['mae_mean']:>10.4f}{winfo['mae_mean']:>11.4f}")
    print("-" * 72)
    print(f"corr Frobenius   GAN={m['gan']['correlation']['frobenius']:.4f}"
          f"   WGAN-GP={m['wgan_gp']['correlation']['frobenius']:.4f}")
    print(f"TSTR R^2         GAN={m['gan']['tstr']['r2_test_real']:.4f}"
          f"   WGAN-GP={m['wgan_gp']['tstr']['r2_test_real']:.4f}"
          f"   (baseline TRTR={m['baseline_trtr']['r2_test_real']:.4f})")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--gan-samples',
        default=os.path.join(PROJECT_ROOT, 'results', 'gan_samples.npy'))
    parser.add_argument(
        '--wgan-samples',
        default=os.path.join(PROJECT_ROOT, 'results', 'wgan_gp_samples.npy'))
    parser.add_argument(
        '--out',
        default=os.path.join(PROJECT_ROOT, 'results', 'evaluation_metrics.json'))
    args = parser.parse_args()

    evaluate(args.gan_samples, args.wgan_samples, args.out)


if __name__ == '__main__':
    main()
