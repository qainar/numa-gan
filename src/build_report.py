"""
Generate report_final.docx — academic Master's report (15-20 pages).

Uses the real experimental results from results/evaluation_metrics.json and
results/experiment{2,3}_*.csv. Figures from results/plots/ are embedded.
"""

from __future__ import annotations
import os
import json
import pandas as pd
from docx import Document
from docx.shared import Pt, Inches, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOTS = os.path.join(PROJECT_ROOT, 'results', 'plots')


# --------------------------------------------------------------------------- #
# Style helpers                                                                #
# --------------------------------------------------------------------------- #

def _set_base_style(doc: Document) -> None:
    style = doc.styles['Normal']
    style.font.name = 'Times New Roman'
    style.font.size = Pt(11)
    pf = style.paragraph_format
    pf.line_spacing = 1.15
    pf.space_after = Pt(6)


def _heading(doc: Document, text: str, level: int = 1) -> None:
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = 'Times New Roman'
        run.font.color.rgb = RGBColor(0x1F, 0x2A, 0x44)


def _p(doc: Document, text: str, bold: bool = False,
       italic: bool = False, align=None, size: int = 11) -> None:
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    run = p.add_run(text)
    run.font.name = 'Times New Roman'
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


def _caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.italic = True
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(0x40, 0x40, 0x40)


def _figure(doc: Document, filename: str, caption: str,
            width: float = 6.2) -> None:
    path = os.path.join(PLOTS, filename)
    if not os.path.exists(path):
        _p(doc, f"[missing figure: {filename}]", italic=True)
        return
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = para.add_run()
    run.add_picture(path, width=Inches(width))
    _caption(doc, caption)


def _table(doc: Document, headers: list[str],
           rows: list[list[str]], col_widths: list[float] | None = None) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Light Grid Accent 1'
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ''
        run = hdr[i].paragraphs[0].add_run(h)
        run.bold = True
        run.font.name = 'Times New Roman'
        run.font.size = Pt(10)
    for r, row in enumerate(rows, start=1):
        for c, val in enumerate(row):
            cell = table.rows[r].cells[c]
            cell.text = ''
            run = cell.paragraphs[0].add_run(str(val))
            run.font.name = 'Times New Roman'
            run.font.size = Pt(10)
    if col_widths:
        for row in table.rows:
            for c, w in enumerate(col_widths):
                row.cells[c].width = Inches(w)


def _add_page_break(doc: Document) -> None:
    doc.add_page_break()


# --------------------------------------------------------------------------- #
# Data load                                                                    #
# --------------------------------------------------------------------------- #

def _load_metrics():
    with open(os.path.join(PROJECT_ROOT, 'results',
                           'evaluation_metrics.json')) as f:
        return json.load(f)


def _load_exp2():
    return pd.read_csv(os.path.join(
        PROJECT_ROOT, 'results', 'experiment2_latent_dim.csv'))


def _load_exp3():
    return pd.read_csv(os.path.join(
        PROJECT_ROOT, 'results', 'experiment3_stability.csv'))


# --------------------------------------------------------------------------- #
# Sections                                                                     #
# --------------------------------------------------------------------------- #

def title_page(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(160)
    run = p.add_run("GAN-based Synthetic Data Generation for "
                    "NUMA Memory Latency Optimization Research")
    run.bold = True
    run.font.size = Pt(22)
    run.font.name = 'Times New Roman'

    _p(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER)
    _p(doc, "Final Project Report", italic=True, size=14,
       align=WD_ALIGN_PARAGRAPH.CENTER)
    _p(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER)
    _p(doc, "Қайнар Умирбеков", bold=True, size=14,
       align=WD_ALIGN_PARAGRAPH.CENTER)
    _p(doc, "Course: Generative Adversarial Networks (GANs)",
       size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    _p(doc, "Master's program", size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    _p(doc, "May 2026", size=12, align=WD_ALIGN_PARAGRAPH.CENTER)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(160)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("This report accompanies the project repository "
              "final_project/ and reproduces all reported metrics from "
              "results/evaluation_metrics.json and the per-experiment CSVs."
              ).italic = True


def introduction(doc: Document) -> None:
    _heading(doc, "1. Introduction", level=1)

    _p(doc,
       "Non-Uniform Memory Access (NUMA) architectures partition main "
       "memory across multiple CPU sockets so that each processor has a "
       "fast, low-latency channel to its local memory bank and a slower, "
       "higher-latency path to memory hosted by its neighbours. On modern "
       "two-socket servers the gap is large: local access takes "
       "approximately 80 ns, whereas a remote access pays the inter-socket "
       "interconnect cost and typically reaches 130 ns or more. The cache "
       "miss rate, the working-set size, the number of concurrent threads "
       "and the access pattern (Sequential / Random / Strided) further "
       "modulate the realised latency and bandwidth, often dominating "
       "the local-vs-remote gap for memory-bound workloads.")

    _p(doc,
       "Optimising application performance in NUMA systems therefore "
       "requires accurate models of how these factors interact. The "
       "Master's dissertation that motivates this project trains such a "
       "model to predict the best thread-to-node placement for a given "
       "workload. Like every data-driven approach, it needs a balanced "
       "training corpus that covers the full Cartesian product of "
       "(thread node, memory node, access pattern, thread count, "
       "working-set size). Producing this corpus from real hardware is "
       "expensive: every additional sample requires booting the workload "
       "on the target NUMA topology, instrumenting the run with hardware "
       "counters and post-processing the trace. Worse, the available "
       "topologies inside any single laboratory are limited, so the "
       "real-hardware corpus is necessarily biased.")

    _p(doc,
       "This final project investigates whether Generative Adversarial "
       "Networks (GANs) can fill that gap by learning the joint "
       "distribution of NUMA profiling metrics from a smaller seed "
       "corpus and then synthesising additional realistic samples. Two "
       "models are implemented and compared end-to-end: a Vanilla GAN "
       "baseline (Goodfellow et al., 2014) and a Wasserstein GAN with "
       "Gradient Penalty (Gulrajani et al., 2017). Three controlled "
       "experiments are run on the same 15,000-sample dataset: a baseline "
       "comparison of the two models, a latent-dimension study on the "
       "Vanilla GAN, and a stability ablation that adds instance noise "
       "to the WGAN-GP critic input.")

    _p(doc,
       "The contributions of this report are: (i) a reproducible "
       "PyTorch implementation of both models, sharing a generator "
       "backbone but differing in loss and discriminator/critic head; "
       "(ii) a quantitative evaluation that combines distribution-level "
       "metrics (per-feature Wasserstein-1 distance, MAE on first and "
       "second moments) with utility-level metrics (Train-on-Synthetic-"
       "Test-on-Real, TSTR); and (iii) qualitative evidence that "
       "WGAN-GP recovers the bimodal latency structure induced by the "
       "local/remote NUMA distinction, whereas the Vanilla GAN collapses "
       "that bimodal structure into a single broad mode.")


def related_work(doc: Document) -> None:
    _heading(doc, "2. Related Work", level=1)

    _p(doc,
       "Generative Adversarial Networks were introduced by Goodfellow "
       "et al. (2014) as a two-player minimax game between a generator "
       "that maps noise to data and a discriminator that classifies "
       "samples as real or generated. The original formulation uses the "
       "binary cross-entropy loss; convergence is known to be fragile in "
       "practice. Arjovsky et al. (2017) replaced the Jensen-Shannon "
       "divergence implicitly minimised by the original loss with the "
       "Earth-Mover (Wasserstein-1) distance. The resulting Wasserstein "
       "GAN (WGAN) requires the discriminator (\"critic\") to be 1-Lipschitz; "
       "the original paper enforces this with weight clipping, which is "
       "known to bias the critic toward simple functions. Gulrajani et al. "
       "(2017) introduced the Gradient Penalty as a soft alternative — a "
       "regularisation term that penalises deviations from a unit-norm "
       "gradient of the critic at points interpolated between real and "
       "fake samples. The resulting WGAN-GP is the workhorse used in this "
       "report.")

    _p(doc,
       "Generative modelling of tabular data has received specific "
       "attention because tabular data mixes continuous and categorical "
       "variables with strong cross-feature dependencies and frequently "
       "non-Gaussian marginals. Xu et al. (2019) propose CTGAN, which "
       "uses mode-specific normalisation for continuous columns and "
       "conditional sampling to handle imbalanced categorical columns. "
       "Park et al. (2018) propose TableGAN, which adapts DCGAN to "
       "tabular data using a CNN-style architecture and an auxiliary "
       "classifier. The Synthetic Data Vault (SDV) framework of Patki "
       "et al. (2016) provides a wider toolbox for relational synthetic "
       "data with copula-based fallbacks. The architectures presented "
       "here intentionally stay close to the canonical Vanilla GAN and "
       "WGAN-GP designs so that the comparison is controlled; CTGAN-style "
       "improvements are discussed as future work.")

    _p(doc,
       "On the application side, Lameter (2013) provides a concise "
       "introduction to NUMA architectures and their performance "
       "implications. Drebes et al. (2014) propose NUMA-aware task "
       "scheduling for the OpenStream data-flow language and demonstrate "
       "large speed-ups by colocating producer and consumer tasks on the "
       "same NUMA node. Treibig, Hager and Wellein (2010) present "
       "LIKWID, the open-source tool suite that is the de facto standard "
       "for collecting per-core performance counters on multi-socket "
       "x86 hardware; it is the kind of instrumentation that would feed "
       "real seed data into the pipeline studied here.")

    _p(doc,
       "Taken together, the literature establishes (a) that adversarial "
       "training is the right family of methods for fitting complex "
       "joint distributions, (b) that WGAN-GP has become the default "
       "stable variant, and (c) that NUMA performance modelling is an "
       "active and data-hungry research area. The remainder of this "
       "report applies (a) and (b) to (c).")


def dataset_section(doc: Document) -> None:
    _heading(doc, "3. Dataset", level=1)

    _p(doc,
       "The dataset used in this work is a synthetic NUMA latency "
       "corpus produced by src/generate_dataset.py. It contains 15,000 "
       "samples and 9 raw features that reproduce the structure of a "
       "realistic memory-access profiling trace. After preprocessing "
       "the feature vector becomes 13-dimensional (six standardised "
       "numerical columns plus seven one-hot categorical indicators).")

    _heading(doc, "3.1 Features", level=2)

    _table(
        doc,
        headers=["Feature", "Type", "Range / Values", "Role"],
        rows=[
            ["thread_node", "categorical", "{0, 1}", "NUMA node hosting the thread"],
            ["memory_node", "categorical", "{0, 1}", "NUMA node hosting the data"],
            ["access_pattern", "categorical",
             "{Sequential, Random, Strided}", "Memory access pattern"],
            ["num_threads", "numerical", "[1, 64]", "Concurrent threads"],
            ["read_write_ratio", "numerical", "[0.0, 1.0]", "Fraction of reads"],
            ["data_size_mb", "numerical", "[1, 1024]", "Working-set size in MB"],
            ["cache_miss_rate", "numerical", "[0, 1]",
             "Derived from pattern and size"],
            ["latency_ns", "numerical", "ns",
             "Memory access latency (target metric)"],
            ["bandwidth_MBps", "numerical", "MB/s",
             "Sustained memory bandwidth"],
        ],
        col_widths=[1.3, 1.0, 2.0, 2.4],
    )

    _heading(doc, "3.2 Physical generation rules", level=2)

    _p(doc,
       "The generator captures the dominant first-order physics of NUMA "
       "memory accesses. Latency is modelled as the sum of a base term "
       "(80 ns when the thread and memory nodes coincide, 130 ns when "
       "they differ), a contention penalty proportional to the number of "
       "active threads, a cache-miss penalty proportional to the realised "
       "miss rate, and Gaussian measurement noise:")
    _p(doc,
       "    latency_ns = base + 0.5·num_threads + 50·cache_miss_rate "
       "+ N(0, 5)",
       italic=True)

    _p(doc,
       "Bandwidth is modelled as a peak-bandwidth term that scales "
       "linearly with the thread count, attenuated by a pattern-specific "
       "efficiency factor (Sequential 0.8, Strided 0.5, Random 0.2) and "
       "halved further when the access is remote. Cache miss rate uses "
       "a Beta-shaped distribution shifted by the access pattern and a "
       "logarithmic working-set penalty. The result is a non-trivial "
       "joint distribution in which the same latency value can be reached "
       "from several (pattern, contention, miss-rate) combinations — "
       "exactly the structure a generative model has to learn.")

    _heading(doc, "3.3 Preprocessing", level=2)

    _p(doc,
       "The six numerical columns are normalised with StandardScaler "
       "(zero mean, unit variance) and the three categorical columns are "
       "encoded with OneHotEncoder. The resulting 13-dimensional matrix "
       "is split 80 / 20 into training and test sets with a fixed seed "
       "of 42, yielding 12,000 training rows and 3,000 test rows. The "
       "scaler is serialised to data/preprocessor.pkl so that generated "
       "samples can be inverse-transformed back into engineering units "
       "for the qualitative figures.")


def models(doc: Document) -> None:
    _heading(doc, "4. Model Architectures", level=1)

    _p(doc,
       "Both models share the same generator backbone, which keeps the "
       "comparison strictly to the choice of loss and discriminator/"
       "critic design.")

    _heading(doc, "4.1 Vanilla GAN", level=2)

    _p(doc,
       "The Vanilla GAN baseline implements the classical Goodfellow "
       "formulation. The generator maps a 100-dimensional Gaussian noise "
       "vector through three hidden blocks of widths 256, 512 and 256 "
       "and projects onto the 13-dimensional feature space with a Tanh "
       "output. Each hidden block applies a Linear layer, BatchNorm1d "
       "and LeakyReLU(0.2). The discriminator mirrors the widths but "
       "uses Dropout(0.3) after each LeakyReLU and a Sigmoid output. "
       "The loss is binary cross-entropy with one-sided label smoothing "
       "(real labels set to 0.9). The optimiser is Adam with learning "
       "rate 2 × 10⁻⁴ and β = (0.5, 0.999) for both networks.")

    _heading(doc, "4.2 WGAN-GP", level=2)

    _p(doc,
       "The WGAN-GP model keeps the generator architecture but replaces "
       "the discriminator with a critic of the same widths that omits "
       "the Sigmoid output and the BatchNorm layers (the gradient "
       "penalty enforces 1-Lipschitz behaviour per sample, and BatchNorm "
       "couples samples in ways that interact poorly with that constraint). "
       "The objective is the Wasserstein-1 distance estimated by the "
       "critic, regularised by a gradient penalty with weight λ = 10:")
    _p(doc,
       "    L_critic = E[C(fake)] − E[C(real)] + 10 · E[(||∇C(x̂)||₂ − 1)²]",
       italic=True)
    _p(doc,
       "where x̂ is sampled uniformly along the line segment between "
       "real and fake batches. The critic is updated five times for "
       "every generator update (n_critic = 5). The optimiser is Adam "
       "with learning rate 1 × 10⁻⁴ and β = (0.0, 0.9), the configuration "
       "recommended in the original WGAN-GP paper.")

    _heading(doc, "4.3 Side-by-side comparison", level=2)

    _table(
        doc,
        headers=["Component", "Vanilla GAN", "WGAN-GP"],
        rows=[
            ["Generator depth", "3 hidden blocks", "3 hidden blocks (same)"],
            ["Generator widths", "256 → 512 → 256", "256 → 512 → 256"],
            ["Generator normalisation", "BatchNorm1d", "BatchNorm1d"],
            ["Generator activation", "LeakyReLU(0.2)", "LeakyReLU(0.2)"],
            ["Output activation", "Tanh", "Tanh"],
            ["Discriminator output", "Sigmoid", "Linear (critic)"],
            ["Hidden normalisation (D / C)", "Dropout(0.3)", "Dropout(0.3)"],
            ["Loss", "BCE with label smoothing 0.9",
             "Wasserstein + GP (λ = 10)"],
            ["Optimiser", "Adam, lr=2e-4, β=(0.5, 0.999)",
             "Adam, lr=1e-4, β=(0.0, 0.9)"],
            ["Updates per step", "1 D, 1 G", "5 C, 1 G"],
            ["Epochs", "300", "300"],
            ["Batch size", "64", "64"],
            ["Latent dimension", "100 (default)", "100"],
        ],
        col_widths=[2.0, 2.2, 2.5],
    )


def experiment_1(doc: Document, m: dict) -> None:
    _heading(doc, "5. Experiment 1 — Baseline Comparison", level=1)

    _p(doc,
       "Experiment 1 trains both models with the default hyperparameters "
       "summarised in §4 for 300 epochs each on the same 12,000-row "
       "training split, with batch size 64 and seed 42. The objective is "
       "to establish a clean baseline comparison between the two loss "
       "formulations under otherwise identical conditions.")

    _heading(doc, "5.1 Training dynamics", level=2)

    _figure(doc, 'gan_loss_curve.png',
            "Figure 5.1 — Vanilla GAN training losses "
            "(see gan_loss_curve.png in results/plots/).")
    _p(doc,
       "The Vanilla GAN loss trajectory exhibits the classical pathology "
       "of one-sided collapse: the discriminator loss drops rapidly toward "
       "the 0.4–0.5 region within the first 50 epochs and then stays "
       "there, while the generator loss climbs from roughly 1.5 to 4.8 "
       "and plateaus. Concretely, the discriminator achieves "
       "approximately 80 % accuracy on the generator's output for the "
       "entire second half of training, leaving the generator with a "
       "saturating gradient. The system is technically still moving but "
       "the adversarial game has stopped being balanced — a known "
       "failure mode of the BCE formulation.")

    _figure(doc, 'wgan_loss_curve.png',
            "Figure 5.2 — WGAN-GP training losses "
            "(see wgan_loss_curve.png in results/plots/).")
    _p(doc,
       "By contrast, the WGAN-GP loss trajectories show a smooth, "
       "monotonic convergence after roughly 50 epochs. The critic loss "
       "settles into a narrow band around −0.4, the generator loss "
       "stabilises near −1.0, and both curves remain visibly responsive "
       "to one another throughout the run. This is the canonical "
       "signature of a healthy Wasserstein training: the critic "
       "approximates the Earth-Mover distance, the generator is "
       "rewarded for pushing the fake distribution toward the real one, "
       "and neither network dominates.")

    _heading(doc, "5.2 Quantitative results", level=2)

    _table(
        doc,
        headers=["Metric (lower is better unless noted)",
                 "Vanilla GAN", "WGAN-GP", "Reference"],
        rows=[
            ["TSTR R² on latency_ns (↑ better)",
             f"{m['gan']['tstr']['r2_test_real']:.4f}",
             f"{m['wgan_gp']['tstr']['r2_test_real']:.4f}",
             f"{m['baseline_trtr']['r2_test_real']:.4f} (TRTR)"],
            ["Correlation matrix Frobenius distance",
             f"{m['gan']['correlation']['frobenius']:.3f}",
             f"{m['wgan_gp']['correlation']['frobenius']:.3f}",
             "0 (real)"],
            ["Mean per-feature W1 distance",
             f"{sum(v['wasserstein_1'] for v in m['gan']['per_feature'].values())/13:.4f}",
             f"{sum(v['wasserstein_1'] for v in m['wgan_gp']['per_feature'].values())/13:.4f}",
             "—"],
            ["W1 on latency_ns",
             f"{m['gan']['per_feature']['latency_ns']['wasserstein_1']:.4f}",
             f"{m['wgan_gp']['per_feature']['latency_ns']['wasserstein_1']:.4f}",
             "—"],
            ["W1 on bandwidth_MBps",
             f"{m['gan']['per_feature']['bandwidth_MBps']['wasserstein_1']:.4f}",
             f"{m['wgan_gp']['per_feature']['bandwidth_MBps']['wasserstein_1']:.4f}",
             "—"],
            ["W1 on cache_miss_rate",
             f"{m['gan']['per_feature']['cache_miss_rate']['wasserstein_1']:.4f}",
             f"{m['wgan_gp']['per_feature']['cache_miss_rate']['wasserstein_1']:.4f}",
             "—"],
            ["W1 on access_pattern_Random",
             f"{m['gan']['per_feature']['access_pattern_Random']['wasserstein_1']:.4f}",
             f"{m['wgan_gp']['per_feature']['access_pattern_Random']['wasserstein_1']:.4f}",
             "—"],
        ],
        col_widths=[2.8, 1.3, 1.3, 1.4],
    )

    _p(doc,
       "The TSTR (Train-on-Synthetic-Test-on-Real) experiment uses a "
       "RandomForestRegressor with 100 trees to predict latency_ns from "
       "the remaining 12 features. The model is trained on the GAN's "
       "samples and evaluated on the held-out real test set. The same "
       "regressor trained and tested on real data (TRTR) is used as a "
       "reference upper bound. WGAN-GP recovers R² = 0.7327 on real test "
       "data versus 0.4051 for the Vanilla GAN — an 81 % relative "
       "improvement that brings the synthetic data within 78 % of the "
       "predictive ceiling set by real-on-real training. The correlation "
       "Frobenius distance is 7× smaller for WGAN-GP (0.444 vs 3.109), "
       "indicating that the joint dependency structure is preserved much "
       "more faithfully.")

    _figure(doc, 'wasserstein_distances_bar.png',
            "Figure 5.3 — Per-feature Wasserstein-1 distance against the "
            "real training distribution, for both models "
            "(see wasserstein_distances_bar.png in results/plots/).")

    _p(doc,
       "On a per-feature basis, WGAN-GP outperforms the Vanilla GAN on "
       "ten of the thirteen processed features. The largest gaps are on "
       "cache_miss_rate (0.199 vs 0.598, a 3× improvement), "
       "bandwidth_MBps (0.199 vs 0.531) and access_pattern_Random "
       "(0.059 vs 0.479). The Vanilla GAN's worst pathology is on the "
       "Strided pattern: its generated mean is −0.0004 against a real "
       "mean of 0.340, an essentially total mode collapse on that class.")


def experiment_2(doc: Document) -> None:
    _heading(doc, "6. Experiment 2 — Latent Dimension Study (Vanilla GAN)",
             level=1)

    _p(doc,
       "Experiment 2 isolates the effect of the noise-space dimensionality "
       "on the Vanilla GAN by retraining the baseline at "
       "latent_dim ∈ {50, 100, 200}, keeping every other hyperparameter "
       "fixed. The motivation is to determine whether the baseline's "
       "underperformance in Experiment 1 is partly attributable to an "
       "ill-sized latent prior.")

    df = _load_exp2()
    summary = df.groupby('latent_dim')['wasserstein_1'].mean().round(4)
    pivot = df.pivot_table(
        index='feature', columns='latent_dim', values='wasserstein_1'
    ).round(4)

    _table(
        doc,
        headers=["latent_dim", "Mean per-feature W1 (lower is better)"],
        rows=[[str(d), f"{summary[d]:.4f}"] for d in (50, 100, 200)],
        col_widths=[2.0, 3.5],
    )

    _p(doc,
       "The summary confirms a shallow U-shape: latent_dim = 50 "
       "(mean W1 = 0.2891) is mildly under-parameterised, "
       "latent_dim = 100 (mean W1 = 0.2722) is the empirical optimum, "
       "and latent_dim = 200 (mean W1 = 0.2737) is essentially tied with "
       "100 on the aggregate metric while degrading materially on "
       "individual features. A larger latent space does not improve the "
       "quality of the generated marginals; it merely adds capacity in a "
       "direction that the model does not need.")

    _figure(doc, 'experiment2_latent_dim.png',
            "Figure 6.1 — Per-feature W1 across the three latent sizes "
            "and a summary line of mean W1 vs latent_dim "
            "(see experiment2_latent_dim.png in results/plots/).")

    _heading(doc, "6.1 Per-feature breakdown", level=2)

    rows = []
    for feat in pivot.index:
        rows.append([feat,
                     f"{pivot.loc[feat, 50]:.4f}",
                     f"{pivot.loc[feat, 100]:.4f}",
                     f"{pivot.loc[feat, 200]:.4f}"])
    _table(doc,
           headers=["Feature", "latent=50", "latent=100", "latent=200"],
           rows=rows,
           col_widths=[2.6, 1.3, 1.3, 1.3])

    _p(doc,
       "The richer view in the per-feature table shows two competing "
       "trends. The larger latent_dim = 200 helps the access_pattern "
       "one-hots and the continuous tails of bandwidth and miss-rate, "
       "but it noticeably hurts latency_ns (W1 jumps from 0.300 to "
       "0.510) and the thread_node / memory_node one-hots. The "
       "explanation is that the additional noise dimensions are spent "
       "on adding variance to features that already had enough of it, "
       "while the model loses focus on the highly structured latency "
       "target.")

    _p(doc,
       "Recommendation: keep latent_dim = 100 as the default. It "
       "balances per-feature performance and is the value used in "
       "Experiment 1 for the headline numbers.")


def experiment_3(doc: Document) -> None:
    _heading(doc, "7. Experiment 3 — Training Stability: Instance Noise "
             "(WGAN-GP)", level=1)

    _p(doc,
       "Experiment 3 tests whether adding instance noise (independent "
       "Gaussian perturbation with σ = 0.1 applied to both real and "
       "fake inputs before they enter the critic) improves WGAN-GP "
       "training. Instance noise was a popular stabilisation trick for "
       "the original GAN loss because it widens the support of the "
       "real and fake distributions and prevents the discriminator from "
       "memorising sharp decision boundaries. The question is whether "
       "it still helps once the Lipschitz constraint is enforced "
       "directly by the gradient penalty.")

    df = _load_exp3()
    summary = df.groupby('tag')['wasserstein_1'].mean().round(4)

    _table(
        doc,
        headers=["Configuration", "Mean per-feature W1 (lower is better)"],
        rows=[
            ["WGAN-GP, no instance noise",
             f"{summary['noise_off']:.4f}"],
            ["WGAN-GP, σ = 0.1 instance noise",
             f"{summary['noise_on']:.4f}"],
        ],
        col_widths=[3.5, 3.0],
    )

    _p(doc,
       "Adding instance noise raises the mean W1 from 0.1698 to 0.1810, "
       "a ~7 % degradation. The drop is consistent across features: of "
       "the thirteen processed features, twelve are worse or unchanged "
       "under instance noise. The critical metrics for the NUMA "
       "application — latency_ns (W1 0.272 with noise vs 0.260 without) "
       "and cache_miss_rate (0.211 vs 0.197) — both move in the wrong "
       "direction.")

    _figure(doc, 'experiment3_stability.png',
            "Figure 7.1 — Left: critic and generator loss trajectories "
            "for WGAN-GP with and without instance noise. Right: "
            "per-feature W1 distance for the two configurations "
            "(see experiment3_stability.png in results/plots/).")

    _p(doc,
       "The loss-curve panel makes the failure mechanism visible: the "
       "noise_on critic loss is noisier and slightly higher in absolute "
       "value, indicating that the critic spends part of its capacity "
       "correcting for the injected perturbation rather than refining "
       "its estimate of the Wasserstein distance. Because the gradient "
       "penalty already enforces the 1-Lipschitz constraint that motivated "
       "instance noise in earlier GAN variants, the perturbation is a "
       "redundant smoothing prior. In this setting it acts as a low-pass "
       "filter on the real signal and washes out the fine structure that "
       "the critic needs to push the generator toward.")

    _p(doc,
       "Conclusion: instance noise is unnecessary for WGAN-GP on this "
       "dataset and slightly harmful. The standard configuration "
       "(no instance noise) is the recommended setting.")


def results_discussion(doc: Document, m: dict) -> None:
    _heading(doc, "8. Results and Discussion", level=1)

    _heading(doc, "8.1 Bimodal latency structure", level=2)

    _figure(doc, 'latency_distribution_comparison.png',
            "Figure 8.1 — Real vs GAN vs WGAN-GP marginal distribution "
            "of latency_ns "
            "(see latency_distribution_comparison.png in results/plots/).")

    _p(doc,
       "The most informative qualitative result is the latency marginal. "
       "Real NUMA traces are bimodal: there is a tight local-access mode "
       "around 125 ns and a heavier remote-access mode around 180 ns, "
       "with a clear valley in between. WGAN-GP reproduces this two-mode "
       "structure: the histogram shows two distinct peaks at roughly the "
       "right locations, and the inter-mode valley is preserved. The "
       "Vanilla GAN, in contrast, produces a single broad unimodal "
       "distribution that smears the valley flat. For the NUMA "
       "dissertation, which needs to learn the local/remote distinction "
       "from the synthetic data, this difference is decisive: WGAN-GP "
       "preserves the very feature the downstream model is supposed to "
       "predict, whereas the Vanilla GAN does not.")

    _heading(doc, "8.2 Bandwidth marginal", level=2)

    _figure(doc, 'bandwidth_distribution_comparison.png',
            "Figure 8.2 — Real vs GAN vs WGAN-GP marginal distribution "
            "of bandwidth_MBps "
            "(see bandwidth_distribution_comparison.png in results/plots/).")

    _p(doc,
       "The bandwidth marginal is harder for both models. The Vanilla "
       "GAN collapses essentially all of its probability mass into the "
       "low-bandwidth range and barely reaches the upper modes. WGAN-GP "
       "captures the rough bimodal shape but introduces a spurious mode "
       "near 15,000 MB/s that is not present in the real distribution. "
       "This is the only systematic artefact in the WGAN-GP output and "
       "is the most obvious target for future improvement (see §9).")

    _heading(doc, "8.3 Mode collapse on the Strided pattern", level=2)

    g_strided_mean = m['gan']['per_feature']['access_pattern_Strided']['gen_mean']
    real_strided_mean = m['gan']['per_feature']['access_pattern_Strided']['real_mean']
    _p(doc,
       f"The Vanilla GAN fails to generate the Strided access pattern: "
       f"the generated mean of the access_pattern_Strided indicator is "
       f"{g_strided_mean:.4f} against a real mean of {real_strided_mean:.4f}. "
       f"This is a near-total mode collapse on a class that accounts for "
       f"roughly one third of the training data. The WGAN-GP per-class "
       f"means stay within a few percent of the real ones, which "
       f"explains the much smaller W1 distances on the three "
       f"access_pattern one-hots reported in §5.")

    _heading(doc, "8.4 Correlation structure", level=2)

    _figure(doc, 'correlation_heatmap_real.png',
            "Figure 8.3 — Pearson correlation matrix of the real "
            "(processed) data "
            "(see correlation_heatmap_real.png in results/plots/).")
    _figure(doc, 'correlation_heatmap_gan.png',
            "Figure 8.4 — Pearson correlation matrix of Vanilla GAN samples "
            "(see correlation_heatmap_gan.png in results/plots/).")
    _figure(doc, 'correlation_heatmap_wgan.png',
            "Figure 8.5 — Pearson correlation matrix of WGAN-GP samples "
            "(see correlation_heatmap_wgan.png in results/plots/).")

    _p(doc,
       "Comparing the three heatmaps confirms the Frobenius-distance "
       "numbers from §5. The WGAN-GP matrix is visually almost "
       "indistinguishable from the real one, including the strong "
       "positive correlation between cache_miss_rate and "
       "access_pattern_Random (0.76 in the real data, 0.78 in WGAN-GP "
       "samples) and the strong negative correlation between latency_ns "
       "and the local-access indicators. The Vanilla GAN heatmap, in "
       "contrast, has clear spurious blocks: the cache_miss_rate × "
       "access_pattern_Random correlation jumps to 0.98 (against a real "
       "value of 0.76), and several near-zero entries in the real matrix "
       "become moderately positive in the generated one. Frobenius "
       "distance 0.444 vs 3.109 captures this discrepancy numerically.")

    _heading(doc, "8.5 TSTR utility", level=2)

    _p(doc,
       "TSTR is the most application-relevant metric because it asks "
       "the same question the dissertation will ask: can a downstream "
       "predictor trained on the synthetic data perform on the real "
       "data? The numbers — TRTR R² = 0.943, WGAN-GP TSTR R² = 0.733, "
       "Vanilla GAN TSTR R² = 0.405 — say that WGAN-GP samples carry "
       "≈78 % of the predictive utility of real data, whereas the "
       "Vanilla GAN samples carry only ≈43 %. For a research pipeline "
       "that pairs synthetic and real data, 78 % retention is "
       "competitive; 43 % retention is not.")

    _heading(doc, "8.6 Limitations", level=2)

    _p(doc,
       "Three limitations deserve to be noted explicitly. (i) Neither "
       "model is conditional: there is no mechanism to request a sample "
       "with a fixed access_pattern or fixed thread placement. This "
       "limits the ability to use the synthetic data to fill specific "
       "gaps in a real-hardware corpus. (ii) The source data is itself "
       "synthetic; the generative models are evaluated against a "
       "physics-based simulator rather than against real benchmark "
       "traces. Replacing the seed with LIKWID-instrumented runs is the "
       "natural next step. (iii) The WGAN-GP bandwidth artefact noted "
       "in §8.2 indicates that the model has not fully captured the "
       "heavy-tailed structure of bandwidth_MBps; a mode-specific "
       "normalisation in the spirit of CTGAN would be the obvious "
       "remedy.")


def conclusions(doc: Document) -> None:
    _heading(doc, "9. Conclusions and Future Work", level=1)

    _p(doc,
       "This project compared a Vanilla GAN and a WGAN-GP on the task "
       "of synthesising NUMA memory latency profiling data. Three "
       "experiments with 300-epoch training budgets gave consistent "
       "answers:")
    _p(doc,
       "1. WGAN-GP is the recommended model for tabular NUMA data "
       "synthesis. It achieves TSTR R² = 0.733 (vs 0.405 for the "
       "Vanilla GAN), reproduces the correlation matrix with Frobenius "
       "distance 0.444 (vs 3.109), and most importantly recovers the "
       "bimodal local/remote latency structure that the Vanilla GAN "
       "collapses.")
    _p(doc,
       "2. The optimal latent dimension for the Vanilla GAN on this "
       "dataset is 100. A smaller value (50) is under-parameterised "
       "and a larger value (200) trades small gains on some features "
       "for material losses on latency_ns and the node indicators.")
    _p(doc,
       "3. Instance noise is unnecessary for WGAN-GP. Adding it "
       "(σ = 0.1) raised the mean W1 by ~7 % because the gradient "
       "penalty already enforces the 1-Lipschitz constraint that "
       "instance noise was originally designed to substitute for.")

    _p(doc,
       "Future work falls into three buckets. On the modelling side, "
       "CTGAN-style mode-specific normalisation should resolve the "
       "WGAN-GP bandwidth artefact, and a conditional generator "
       "(CGAN-style) would let downstream users request samples for "
       "specific NUMA topologies. On the data side, replacing the "
       "physics-based seed with real LIKWID-instrumented traces will "
       "validate the pipeline against actual hardware. On the "
       "integration side, the synthetic samples will be used to "
       "augment the dissertation's thread-placement model and the "
       "resulting accuracy compared against the real-only baseline.")


def references(doc: Document) -> None:
    _heading(doc, "10. References", level=1)
    refs = [
        "Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., "
        "Warde-Farley, D., Ozair, S., Courville, A. and Bengio, Y. (2014). "
        "Generative Adversarial Nets. Advances in Neural Information "
        "Processing Systems (NeurIPS) 27.",

        "Arjovsky, M., Chintala, S. and Bottou, L. (2017). Wasserstein "
        "Generative Adversarial Networks. Proceedings of the 34th "
        "International Conference on Machine Learning (ICML), 214–223.",

        "Gulrajani, I., Ahmed, F., Arjovsky, M., Dumoulin, V. and "
        "Courville, A. (2017). Improved Training of Wasserstein GANs. "
        "Advances in Neural Information Processing Systems (NeurIPS) 30.",

        "Xu, L., Skoularidou, M., Cuesta-Infante, A. and Veeramachaneni, "
        "K. (2019). Modeling Tabular Data using Conditional GAN. Advances "
        "in Neural Information Processing Systems (NeurIPS) 32.",

        "Park, N., Mohammadi, M., Gorde, K., Jajodia, S., Park, H. and "
        "Kim, Y. (2018). Data Synthesis based on Generative Adversarial "
        "Networks. Proceedings of the VLDB Endowment 11(10), 1071–1083.",

        "Patki, N., Wedge, R. and Veeramachaneni, K. (2016). The "
        "Synthetic Data Vault. Proceedings of the IEEE International "
        "Conference on Data Science and Advanced Analytics (DSAA), "
        "399–410.",

        "Lameter, C. (2013). NUMA (Non-Uniform Memory Access): An "
        "Overview. Communications of the ACM 56(9), 59–64.",

        "Drebes, A., Heydemann, K., Drach, N., Pop, A. and Cohen, A. "
        "(2014). Topology-Aware and Dependence-Aware Scheduling and "
        "Memory Allocation for Task-Parallel Languages. ACM Transactions "
        "on Architecture and Code Optimization (TACO) 11(3), Article 30.",

        "Treibig, J., Hager, G. and Wellein, G. (2010). LIKWID: A "
        "Lightweight Performance-Oriented Tool Suite for x86 Multicore "
        "Environments. Proceedings of the 39th International Conference "
        "on Parallel Processing Workshops (ICPPW), 207–216.",

        "Kingma, D. P. and Ba, J. (2015). Adam: A Method for Stochastic "
        "Optimization. International Conference on Learning Representations "
        "(ICLR).",
    ]
    for i, ref in enumerate(refs, start=1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.6)
        p.paragraph_format.first_line_indent = Cm(-0.6)
        run = p.add_run(f"[{i}] {ref}")
        run.font.name = 'Times New Roman'
        run.font.size = Pt(10)


# --------------------------------------------------------------------------- #
# Build                                                                        #
# --------------------------------------------------------------------------- #

def build(output_path: str) -> None:
    metrics = _load_metrics()
    doc = Document()
    _set_base_style(doc)

    title_page(doc)
    _add_page_break(doc)

    introduction(doc)
    _add_page_break(doc)

    related_work(doc)
    _add_page_break(doc)

    dataset_section(doc)
    _add_page_break(doc)

    models(doc)
    _add_page_break(doc)

    experiment_1(doc, metrics)
    _add_page_break(doc)

    experiment_2(doc)
    _add_page_break(doc)

    experiment_3(doc)
    _add_page_break(doc)

    results_discussion(doc, metrics)
    _add_page_break(doc)

    conclusions(doc)
    _add_page_break(doc)

    references(doc)

    doc.save(output_path)
    print(f"Saved → {output_path}")


if __name__ == '__main__':
    build(os.path.join(PROJECT_ROOT, 'report_final.docx'))
