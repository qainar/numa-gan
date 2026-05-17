"""
Unified training entry-point.

Usage examples:
  python train.py --experiment 1                 # GAN + WGAN-GP baseline
  python train.py --experiment 2                 # GAN latent-dim study {50,100,200}
  python train.py --experiment 3                 # WGAN-GP stability w/wo instance noise
  python train.py --model gan        --epochs 300
  python train.py --model wgan_gp    --epochs 300
"""

from __future__ import annotations

import os
import csv
import json
import random
import argparse
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from gan_baseline import Generator as GANGenerator
from gan_baseline import Discriminator as GANDiscriminator
from gan_baseline import weights_init
from wgan_gp import Generator as WGANGenerator
from wgan_gp import Critic, gradient_penalty


# --------------------------------------------------------------------------- #
# Repro / device                                                              #
# --------------------------------------------------------------------------- #

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device('mps')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


# --------------------------------------------------------------------------- #
# Data loading                                                                #
# --------------------------------------------------------------------------- #

def load_train_data() -> torch.Tensor:
    path = os.path.join(PROJECT_ROOT, 'data', 'train_data.pkl')
    df = pd.read_pickle(path)
    return torch.tensor(df.values, dtype=torch.float32)


def make_loader(tensor: torch.Tensor, batch_size: int, seed: int = 42) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        TensorDataset(tensor),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        generator=g,
    )


# --------------------------------------------------------------------------- #
# Generic helpers                                                             #
# --------------------------------------------------------------------------- #

@dataclass
class TrainConfig:
    model: str
    epochs: int = 300
    batch_size: int = 64
    latent_dim: int = 100
    lr: float = 2e-4
    beta1: float = 0.5
    beta2: float = 0.999
    n_critic: int = 5
    gp_lambda: float = 10.0
    label_smooth: float = 0.9
    instance_noise_std: float = 0.0
    checkpoint_every: int = 50
    seed: int = 42
    run_name: str = 'default'
    losses_csv: Optional[str] = None
    ckpt_dir: Optional[str] = None
    samples_path: Optional[str] = None


def save_checkpoint_safe(state: dict, path: str) -> None:
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(state, path)
    except Exception as exc:                                            # noqa: BLE001
        print(f"[warn] failed to save checkpoint {path}: {exc}")


def write_loss_header(path: str, columns: list[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        csv.writer(f).writerow(columns)


def append_loss_row(path: str, row: list) -> None:
    with open(path, 'a', newline='') as f:
        csv.writer(f).writerow(row)


# --------------------------------------------------------------------------- #
# Vanilla GAN training                                                        #
# --------------------------------------------------------------------------- #

def train_gan(cfg: TrainConfig, device: torch.device) -> dict:
    set_seed(cfg.seed)
    data_tensor = load_train_data()
    loader = make_loader(data_tensor, cfg.batch_size, cfg.seed)
    input_dim = data_tensor.shape[1]

    G = GANGenerator(latent_dim=cfg.latent_dim, output_dim=input_dim).to(device)
    D = GANDiscriminator(input_dim=input_dim).to(device)
    G.apply(weights_init); D.apply(weights_init)

    optG = torch.optim.Adam(G.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    optD = torch.optim.Adam(D.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    bce = torch.nn.BCELoss()

    losses_csv = cfg.losses_csv or os.path.join(
        PROJECT_ROOT, 'results', 'gan_losses.csv')
    ckpt_dir = cfg.ckpt_dir or os.path.join(
        PROJECT_ROOT, 'models', 'gan')
    write_loss_header(losses_csv, ['epoch', 'd_loss', 'g_loss'])

    pbar = tqdm(range(1, cfg.epochs + 1), desc=f"GAN[{cfg.run_name}]")
    for epoch in pbar:
        d_running, g_running, batches = 0.0, 0.0, 0
        for (real,) in loader:
            real = real.to(device)
            bs = real.size(0)
            if cfg.instance_noise_std > 0.0:
                real_in = real + torch.randn_like(real) * cfg.instance_noise_std
            else:
                real_in = real

            # --- D step ---
            optD.zero_grad(set_to_none=True)
            real_labels = torch.full((bs, 1), cfg.label_smooth, device=device)
            fake_labels = torch.zeros((bs, 1), device=device)
            d_real = D(real_in)
            d_loss_real = bce(d_real, real_labels)

            z = torch.randn(bs, cfg.latent_dim, device=device)
            fake = G(z)
            if cfg.instance_noise_std > 0.0:
                fake_in = fake + torch.randn_like(fake) * cfg.instance_noise_std
            else:
                fake_in = fake
            d_fake = D(fake_in.detach())
            d_loss_fake = bce(d_fake, fake_labels)

            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            optD.step()

            # --- G step ---
            optG.zero_grad(set_to_none=True)
            z = torch.randn(bs, cfg.latent_dim, device=device)
            fake = G(z)
            if cfg.instance_noise_std > 0.0:
                fake_in = fake + torch.randn_like(fake) * cfg.instance_noise_std
            else:
                fake_in = fake
            g_pred = D(fake_in)
            g_loss = bce(g_pred, torch.ones((bs, 1), device=device))
            g_loss.backward()
            optG.step()

            d_running += d_loss.item()
            g_running += g_loss.item()
            batches += 1

        d_avg, g_avg = d_running / batches, g_running / batches
        append_loss_row(losses_csv, [epoch, d_avg, g_avg])
        pbar.set_postfix(d=f"{d_avg:.3f}", g=f"{g_avg:.3f}")

        if epoch % cfg.checkpoint_every == 0 or epoch == cfg.epochs:
            save_checkpoint_safe(
                {'epoch': epoch, 'G': G.state_dict(), 'D': D.state_dict(),
                 'config': asdict(cfg)},
                os.path.join(ckpt_dir, f"{cfg.run_name}_epoch_{epoch}.pt"),
            )

    # Sample for downstream evaluation.
    G.eval()
    with torch.no_grad():
        n_samples = data_tensor.shape[0]
        z = torch.randn(n_samples, cfg.latent_dim, device=device)
        samples = G(z).cpu().numpy()
    samples_path = cfg.samples_path or os.path.join(
        PROJECT_ROOT, 'results', f'gan_samples_{cfg.run_name}.npy')
    os.makedirs(os.path.dirname(samples_path), exist_ok=True)
    np.save(samples_path, samples)

    return {
        'model': 'gan', 'run_name': cfg.run_name,
        'losses_csv': losses_csv, 'samples_path': samples_path,
        'ckpt_dir': ckpt_dir,
    }


# --------------------------------------------------------------------------- #
# WGAN-GP training                                                            #
# --------------------------------------------------------------------------- #

def train_wgan_gp(cfg: TrainConfig, device: torch.device) -> dict:
    set_seed(cfg.seed)
    data_tensor = load_train_data()
    loader = make_loader(data_tensor, cfg.batch_size, cfg.seed)
    input_dim = data_tensor.shape[1]

    G = WGANGenerator(latent_dim=cfg.latent_dim, output_dim=input_dim).to(device)
    C = Critic(input_dim=input_dim).to(device)
    G.apply(weights_init); C.apply(weights_init)

    optG = torch.optim.Adam(G.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    optC = torch.optim.Adam(C.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))

    losses_csv = cfg.losses_csv or os.path.join(
        PROJECT_ROOT, 'results', 'wgan_gp_losses.csv')
    ckpt_dir = cfg.ckpt_dir or os.path.join(
        PROJECT_ROOT, 'models', 'wgan_gp')
    write_loss_header(losses_csv, ['epoch', 'c_loss', 'g_loss'])

    pbar = tqdm(range(1, cfg.epochs + 1), desc=f"WGAN-GP[{cfg.run_name}]")
    data_iter = iter(loader)

    for epoch in pbar:
        c_running, g_running, n_g = 0.0, 0.0, 0
        c_steps_seen = 0
        # We iterate batches; every n_critic critic-steps -> one G step.
        for (real,) in loader:
            real = real.to(device)
            bs = real.size(0)
            if cfg.instance_noise_std > 0.0:
                real_in = real + torch.randn_like(real) * cfg.instance_noise_std
            else:
                real_in = real

            # --- Critic step ---
            optC.zero_grad(set_to_none=True)
            z = torch.randn(bs, cfg.latent_dim, device=device)
            with torch.no_grad():
                fake = G(z)
            if cfg.instance_noise_std > 0.0:
                fake_in = fake + torch.randn_like(fake) * cfg.instance_noise_std
            else:
                fake_in = fake

            c_real = C(real_in).mean()
            c_fake = C(fake_in).mean()
            gp = gradient_penalty(C, real_in, fake_in, device)
            c_loss = c_fake - c_real + cfg.gp_lambda * gp
            c_loss.backward()
            optC.step()
            c_running += c_loss.item()
            c_steps_seen += 1

            # --- Generator step every n_critic critic updates ---
            if c_steps_seen % cfg.n_critic == 0:
                optG.zero_grad(set_to_none=True)
                z = torch.randn(bs, cfg.latent_dim, device=device)
                fake = G(z)
                if cfg.instance_noise_std > 0.0:
                    fake_in = fake + torch.randn_like(fake) * cfg.instance_noise_std
                else:
                    fake_in = fake
                g_loss = -C(fake_in).mean()
                g_loss.backward()
                optG.step()
                g_running += g_loss.item()
                n_g += 1

        c_avg = c_running / max(c_steps_seen, 1)
        g_avg = g_running / max(n_g, 1)
        append_loss_row(losses_csv, [epoch, c_avg, g_avg])
        pbar.set_postfix(c=f"{c_avg:.3f}", g=f"{g_avg:.3f}")

        if epoch % cfg.checkpoint_every == 0 or epoch == cfg.epochs:
            save_checkpoint_safe(
                {'epoch': epoch, 'G': G.state_dict(), 'C': C.state_dict(),
                 'config': asdict(cfg)},
                os.path.join(ckpt_dir, f"{cfg.run_name}_epoch_{epoch}.pt"),
            )

    G.eval()
    with torch.no_grad():
        n_samples = data_tensor.shape[0]
        z = torch.randn(n_samples, cfg.latent_dim, device=device)
        samples = G(z).cpu().numpy()
    samples_path = cfg.samples_path or os.path.join(
        PROJECT_ROOT, 'results', f'wgan_gp_samples_{cfg.run_name}.npy')
    os.makedirs(os.path.dirname(samples_path), exist_ok=True)
    np.save(samples_path, samples)

    return {
        'model': 'wgan_gp', 'run_name': cfg.run_name,
        'losses_csv': losses_csv, 'samples_path': samples_path,
        'ckpt_dir': ckpt_dir,
    }


# --------------------------------------------------------------------------- #
# Experiments                                                                 #
# --------------------------------------------------------------------------- #

def experiment_1(device: torch.device, epochs: int) -> list[dict]:
    """Baseline comparison: GAN vs WGAN-GP with default hyperparams."""
    print("\n=== Experiment 1: Baseline GAN vs WGAN-GP ===")
    runs = []
    runs.append(train_gan(TrainConfig(
        model='gan', epochs=epochs, run_name='baseline',
        losses_csv=os.path.join(PROJECT_ROOT, 'results', 'gan_losses.csv'),
        samples_path=os.path.join(PROJECT_ROOT, 'results', 'gan_samples.npy'),
    ), device))
    runs.append(train_wgan_gp(TrainConfig(
        model='wgan_gp', epochs=epochs, run_name='baseline',
        lr=1e-4, beta1=0.0, beta2=0.9,
        losses_csv=os.path.join(PROJECT_ROOT, 'results', 'wgan_gp_losses.csv'),
        samples_path=os.path.join(PROJECT_ROOT, 'results', 'wgan_gp_samples.npy'),
    ), device))
    return runs


def experiment_2(device: torch.device, epochs: int) -> list[dict]:
    """Latent dimension study (GAN only): 50, 100, 200."""
    print("\n=== Experiment 2: Latent-dim study (GAN) ===")
    from scipy.stats import wasserstein_distance
    data = pd.read_pickle(os.path.join(PROJECT_ROOT, 'data', 'train_data.pkl'))
    real = data.values
    rows = []
    runs = []
    for d in (50, 100, 200):
        run = train_gan(TrainConfig(
            model='gan', epochs=epochs, latent_dim=d,
            run_name=f"latent{d}",
            losses_csv=os.path.join(
                PROJECT_ROOT, 'results', f'gan_losses_latent{d}.csv'),
            ckpt_dir=os.path.join(
                PROJECT_ROOT, 'models', 'gan_latent_study', f'latent{d}'),
            samples_path=os.path.join(
                PROJECT_ROOT, 'results', f'gan_samples_latent{d}.npy'),
        ), device)
        runs.append(run)
        fake = np.load(run['samples_path'])
        for i, col in enumerate(data.columns):
            w1 = wasserstein_distance(real[:, i], fake[:, i])
            rows.append({'latent_dim': d, 'feature': col, 'wasserstein_1': w1})
    df = pd.DataFrame(rows)
    out = os.path.join(PROJECT_ROOT, 'results', 'experiment2_latent_dim.csv')
    df.to_csv(out, index=False)
    print(f"Saved → {out}")
    return runs


def experiment_3(device: torch.device, epochs: int) -> list[dict]:
    """Stability of WGAN-GP with vs without instance noise (std=0.1)."""
    print("\n=== Experiment 3: WGAN-GP instance noise ablation ===")
    from scipy.stats import wasserstein_distance
    data = pd.read_pickle(os.path.join(PROJECT_ROOT, 'data', 'train_data.pkl'))
    real = data.values
    rows = []
    runs = []
    for noise, tag in [(0.0, 'noise_off'), (0.1, 'noise_on')]:
        run = train_wgan_gp(TrainConfig(
            model='wgan_gp', epochs=epochs, run_name=tag,
            lr=1e-4, beta1=0.0, beta2=0.9,
            instance_noise_std=noise,
            losses_csv=os.path.join(
                PROJECT_ROOT, 'results', f'wgan_gp_losses_{tag}.csv'),
            ckpt_dir=os.path.join(
                PROJECT_ROOT, 'models', 'wgan_gp_stability', tag),
            samples_path=os.path.join(
                PROJECT_ROOT, 'results', f'wgan_gp_samples_{tag}.npy'),
        ), device)
        runs.append(run)
        fake = np.load(run['samples_path'])
        for i, col in enumerate(data.columns):
            w1 = wasserstein_distance(real[:, i], fake[:, i])
            rows.append({'instance_noise_std': noise, 'tag': tag,
                         'feature': col, 'wasserstein_1': w1})
    df = pd.DataFrame(rows)
    out = os.path.join(PROJECT_ROOT, 'results', 'experiment3_stability.csv')
    df.to_csv(out, index=False)
    print(f"Saved → {out}")
    return runs


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=int, choices=[1, 2, 3],
                        default=None, help='Run a packaged experiment.')
    parser.add_argument('--model', choices=['gan', 'wgan_gp'], default=None,
                        help='Train a single model (ignored if --experiment).')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--latent-dim', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--instance-noise-std', type=float, default=0.0)
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device}")

    if args.experiment == 1:
        results = experiment_1(device, args.epochs)
    elif args.experiment == 2:
        results = experiment_2(device, args.epochs)
    elif args.experiment == 3:
        results = experiment_3(device, args.epochs)
    elif args.model == 'gan':
        results = [train_gan(TrainConfig(
            model='gan', epochs=args.epochs, batch_size=args.batch_size,
            latent_dim=args.latent_dim, seed=args.seed,
            instance_noise_std=args.instance_noise_std,
            run_name='manual'), device)]
    elif args.model == 'wgan_gp':
        results = [train_wgan_gp(TrainConfig(
            model='wgan_gp', epochs=args.epochs, batch_size=args.batch_size,
            latent_dim=args.latent_dim, seed=args.seed,
            instance_noise_std=args.instance_noise_std,
            lr=1e-4, beta1=0.0, beta2=0.9,
            run_name='manual'), device)]
    else:
        parser.error('Pick --experiment {1,2,3} or --model {gan,wgan_gp}.')

    print("\nTraining runs complete:")
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
