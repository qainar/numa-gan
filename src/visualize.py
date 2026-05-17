"""
Produce all required figures for the report.

Outputs (results/plots/):
  1.  gan_loss_curve.png
  2.  wgan_loss_curve.png
  3.  latency_distribution_comparison.png
  4.  bandwidth_distribution_comparison.png
  5.  correlation_heatmap_real.png
  6.  correlation_heatmap_gan.png
  7.  correlation_heatmap_wgan.png
  8.  wasserstein_distances_bar.png
  9.  experiment2_latent_dim.png
  10. experiment3_stability.png
"""

from __future__ import annotations

import os
import pickle
import argparse
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wasserstein_distance


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOTS_DIR = os.path.join(PROJECT_ROOT, 'results', 'plots')

sns.set_theme(style='whitegrid', context='notebook')
PALETTE = {
    'real': '#1f77b4',
    'gan': '#d62728',
    'wgan': '#2ca02c',
}


# --------------------------------------------------------------------------- #
# Loading utilities                                                           #
# --------------------------------------------------------------------------- #

def _load_preprocessor():
    with open(os.path.join(PROJECT_ROOT, 'data', 'preprocessor.pkl'), 'rb') as f:
        return pickle.load(f)


def _load_real_processed() -> pd.DataFrame:
    return pd.read_pickle(os.path.join(PROJECT_ROOT, 'data', 'train_data.pkl'))


def _inverse_numerical(arr: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """
    Invert StandardScaler on the numerical columns only. The first 6 columns
    of the 13-dim feature vector are numerical (StandardScaler-normalised).
    """
    pre = _load_preprocessor()
    scaler = pre.named_transformers_['num']
    num_cols = [
        'num_threads', 'read_write_ratio', 'data_size_mb',
        'cache_miss_rate', 'latency_ns', 'bandwidth_MBps',
    ]
    df = pd.DataFrame(arr, columns=columns).copy()
    df[num_cols] = scaler.inverse_transform(df[num_cols].values)
    return df


def _load_samples(name: str, columns: list[str]) -> pd.DataFrame:
    path = os.path.join(PROJECT_ROOT, 'results', name)
    arr = np.load(path)
    return pd.DataFrame(arr, columns=columns)


def _load_samples_inverted(name: str, columns: list[str]) -> pd.DataFrame:
    path = os.path.join(PROJECT_ROOT, 'results', name)
    arr = np.load(path)
    return _inverse_numerical(arr, columns)


# --------------------------------------------------------------------------- #
# Individual plots                                                            #
# --------------------------------------------------------------------------- #

def plot_gan_loss() -> None:
    csv = os.path.join(PROJECT_ROOT, 'results', 'gan_losses.csv')
    if not os.path.exists(csv):
        print(f"[skip] {csv} missing"); return
    df = pd.read_csv(csv)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(df['epoch'], df['d_loss'], label='Discriminator loss',
            color='#1f77b4', lw=1.8)
    ax.plot(df['epoch'], df['g_loss'], label='Generator loss',
            color='#d62728', lw=1.8)
    ax.set_xlabel('Epoch'); ax.set_ylabel('BCE loss')
    ax.set_title('Vanilla GAN training losses')
    ax.legend(); fig.tight_layout()
    out = os.path.join(PLOTS_DIR, 'gan_loss_curve.png')
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"Saved → {out}")


def plot_wgan_loss() -> None:
    csv = os.path.join(PROJECT_ROOT, 'results', 'wgan_gp_losses.csv')
    if not os.path.exists(csv):
        print(f"[skip] {csv} missing"); return
    df = pd.read_csv(csv)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(df['epoch'], df['c_loss'], label='Critic loss',
            color='#1f77b4', lw=1.8)
    ax.plot(df['epoch'], df['g_loss'], label='Generator loss',
            color='#d62728', lw=1.8)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Wasserstein loss')
    ax.set_title('WGAN-GP training losses')
    ax.legend(); fig.tight_layout()
    out = os.path.join(PLOTS_DIR, 'wgan_loss_curve.png')
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"Saved → {out}")


def _distribution_plot(feature: str, filename: str, title: str) -> None:
    real_proc = _load_real_processed()
    columns = list(real_proc.columns)
    pre = _load_preprocessor()
    num_cols = ['num_threads', 'read_write_ratio', 'data_size_mb',
                'cache_miss_rate', 'latency_ns', 'bandwidth_MBps']
    real_inverted = real_proc.copy()
    real_inverted[num_cols] = pre.named_transformers_['num'].inverse_transform(
        real_proc[num_cols].values)

    gan = _load_samples_inverted('gan_samples.npy', columns)
    wgan = _load_samples_inverted('wgan_gp_samples.npy', columns)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.histplot(real_inverted[feature], bins=60, stat='density',
                 color=PALETTE['real'], alpha=0.55, label='Real',
                 ax=ax, kde=True)
    sns.histplot(gan[feature], bins=60, stat='density',
                 color=PALETTE['gan'], alpha=0.45, label='GAN',
                 ax=ax, kde=True)
    sns.histplot(wgan[feature], bins=60, stat='density',
                 color=PALETTE['wgan'], alpha=0.45, label='WGAN-GP',
                 ax=ax, kde=True)
    ax.set_title(title)
    ax.set_xlabel(feature); ax.set_ylabel('Density')
    ax.legend(); fig.tight_layout()
    out = os.path.join(PLOTS_DIR, filename)
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"Saved → {out}")


def plot_latency_distribution() -> None:
    _distribution_plot(
        'latency_ns',
        'latency_distribution_comparison.png',
        'NUMA memory latency (ns): Real vs GAN vs WGAN-GP',
    )


def plot_bandwidth_distribution() -> None:
    _distribution_plot(
        'bandwidth_MBps',
        'bandwidth_distribution_comparison.png',
        'NUMA memory bandwidth (MB/s): Real vs GAN vs WGAN-GP',
    )


def _corr_heatmap(df: pd.DataFrame, filename: str, title: str) -> None:
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sns.heatmap(corr, ax=ax, cmap='RdBu_r', center=0, vmin=-1, vmax=1,
                square=True, annot=True, fmt='.2f', annot_kws={'size': 7},
                cbar_kws={'shrink': 0.75})
    ax.set_title(title)
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, filename)
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"Saved → {out}")


def plot_correlation_heatmaps() -> None:
    real = _load_real_processed()
    columns = list(real.columns)
    _corr_heatmap(real, 'correlation_heatmap_real.png',
                  'Correlation matrix — Real data (processed)')

    if os.path.exists(os.path.join(PROJECT_ROOT, 'results', 'gan_samples.npy')):
        gan = _load_samples('gan_samples.npy', columns)
        _corr_heatmap(gan, 'correlation_heatmap_gan.png',
                      'Correlation matrix — GAN-generated data')

    wp = os.path.join(PROJECT_ROOT, 'results', 'wgan_gp_samples.npy')
    if os.path.exists(wp):
        wgan = _load_samples('wgan_gp_samples.npy', columns)
        _corr_heatmap(wgan, 'correlation_heatmap_wgan.png',
                      'Correlation matrix — WGAN-GP-generated data')


def plot_wasserstein_bar() -> None:
    real = _load_real_processed()
    columns = list(real.columns)
    paths = {
        'GAN': os.path.join(PROJECT_ROOT, 'results', 'gan_samples.npy'),
        'WGAN-GP': os.path.join(PROJECT_ROOT, 'results', 'wgan_gp_samples.npy'),
    }
    records = []
    for label, path in paths.items():
        if not os.path.exists(path):
            continue
        fake = _load_samples(os.path.basename(path), columns)
        for col in columns:
            w1 = wasserstein_distance(real[col].values, fake[col].values)
            records.append({'feature': col, 'model': label, 'wasserstein_1': w1})
    if not records:
        print('[skip] no samples for W1 bar plot'); return
    df = pd.DataFrame(records)
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.barplot(data=df, x='feature', y='wasserstein_1', hue='model',
                palette={'GAN': PALETTE['gan'], 'WGAN-GP': PALETTE['wgan']},
                ax=ax)
    ax.set_title('Per-feature Wasserstein-1 distance vs real distribution')
    ax.set_ylabel('W1 distance (smaller is better)')
    ax.set_xlabel('Feature (processed space)')
    ax.tick_params(axis='x', rotation=35)
    for lbl in ax.get_xticklabels():
        lbl.set_horizontalalignment('right')
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, 'wasserstein_distances_bar.png')
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"Saved → {out}")


def plot_experiment2() -> None:
    csv = os.path.join(PROJECT_ROOT, 'results', 'experiment2_latent_dim.csv')
    if not os.path.exists(csv):
        print(f"[skip] {csv} missing"); return
    df = pd.read_csv(csv)
    pivot = df.pivot_table(
        index='feature', columns='latent_dim', values='wasserstein_1'
    )
    # mean across features as a summary line
    summary = df.groupby('latent_dim')['wasserstein_1'].mean().reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5),
                                   gridspec_kw={'width_ratios': [2, 1]})
    pivot.plot(kind='bar', ax=ax1, colormap='viridis',
               edgecolor='black', linewidth=0.4)
    ax1.set_title('Experiment 2: W1 distance per feature vs latent dim')
    ax1.set_ylabel('Wasserstein-1 distance')
    ax1.set_xlabel('Feature')
    ax1.tick_params(axis='x', rotation=35)
    for lbl in ax1.get_xticklabels():
        lbl.set_horizontalalignment('right')
    ax1.legend(title='latent_dim')

    ax2.plot(summary['latent_dim'], summary['wasserstein_1'],
             marker='o', lw=2.0, color='#7b3294')
    ax2.set_title('Mean W1 distance vs latent_dim')
    ax2.set_xlabel('latent_dim')
    ax2.set_ylabel('mean W1')
    ax2.set_xticks(summary['latent_dim'])
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, 'experiment2_latent_dim.png')
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"Saved → {out}")


def plot_experiment3() -> None:
    csv = os.path.join(PROJECT_ROOT, 'results', 'experiment3_stability.csv')
    if not os.path.exists(csv):
        print(f"[skip] {csv} missing"); return
    w1_df = pd.read_csv(csv)

    losses = {}
    for tag in ('noise_off', 'noise_on'):
        path = os.path.join(PROJECT_ROOT, 'results',
                            f'wgan_gp_losses_{tag}.csv')
        if os.path.exists(path):
            losses[tag] = pd.read_csv(path)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    for tag, df in losses.items():
        ax.plot(df['epoch'], df['c_loss'],
                label=f'Critic loss ({tag})',
                lw=1.6, alpha=0.85)
        ax.plot(df['epoch'], df['g_loss'],
                label=f'Generator loss ({tag})',
                lw=1.6, ls='--', alpha=0.85)
    ax.set_title('Experiment 3: WGAN-GP losses with/without instance noise')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.legend(fontsize=8)

    ax = axes[1]
    sns.barplot(data=w1_df, x='feature', y='wasserstein_1', hue='tag',
                ax=ax, palette={'noise_off': '#1f77b4', 'noise_on': '#d62728'})
    ax.set_title('Per-feature W1 distance: noise off vs on')
    ax.set_ylabel('W1 distance'); ax.set_xlabel('Feature')
    ax.tick_params(axis='x', rotation=35)
    for lbl in ax.get_xticklabels():
        lbl.set_horizontalalignment('right')
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, 'experiment3_stability.png')
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"Saved → {out}")


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #

PLOTS = {
    'gan_loss': plot_gan_loss,
    'wgan_loss': plot_wgan_loss,
    'latency': plot_latency_distribution,
    'bandwidth': plot_bandwidth_distribution,
    'correlations': plot_correlation_heatmaps,
    'wasserstein': plot_wasserstein_bar,
    'experiment2': plot_experiment2,
    'experiment3': plot_experiment3,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', nargs='*', choices=list(PLOTS.keys()),
                        help='Only render selected plots.')
    args = parser.parse_args()

    os.makedirs(PLOTS_DIR, exist_ok=True)
    selected = args.only if args.only else list(PLOTS.keys())
    for name in selected:
        print(f"\n--- {name} ---")
        PLOTS[name]()


if __name__ == '__main__':
    main()
