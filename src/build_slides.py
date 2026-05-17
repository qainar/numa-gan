"""
Generate presentation_final.pptx — 12-slide deck for the final project.
"""

from __future__ import annotations
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOTS = os.path.join(PROJECT_ROOT, 'results', 'plots')

NAVY = RGBColor(0x1F, 0x2A, 0x44)
ACCENT = RGBColor(0x2C, 0x86, 0xC1)
DARK = RGBColor(0x22, 0x22, 0x22)
GREY = RGBColor(0x55, 0x55, 0x55)
BG = RGBColor(0xF7, 0xF8, 0xFA)
RED = RGBColor(0xC0, 0x39, 0x2B)
GREEN = RGBColor(0x1E, 0x88, 0x4D)


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #

def _blank_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    # background
    bg = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = BG
    bg.line.fill.background()
    bg.shadow.inherit = False
    # left accent bar
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.18), prs.slide_height)
    bar.fill.solid(); bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    return slide


def _title(slide, text: str, *, top: float = 0.35, size: int = 30):
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(top),
                                  Inches(12.3), Inches(0.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    run = p.add_run()
    run.text = text
    run.font.bold = True
    run.font.size = Pt(size)
    run.font.color.rgb = NAVY
    run.font.name = 'Calibri'


def _subtitle(slide, text: str, *, top: float = 1.05, size: int = 16):
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(top),
                                  Inches(12.3), Inches(0.5))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.color.rgb = ACCENT
    run.font.italic = True
    run.font.name = 'Calibri'


def _bullets(slide, items: list[str], *,
             left: float = 0.6, top: float = 1.7,
             width: float = 12.0, height: float = 5.5,
             size: int = 16):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top),
                                  Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(8)
        run = p.add_run()
        run.text = f"•  {item}"
        run.font.size = Pt(size)
        run.font.color.rgb = DARK
        run.font.name = 'Calibri'


def _image(slide, filename: str, *,
           left: float, top: float,
           width: float | None = None,
           height: float | None = None):
    path = os.path.join(PLOTS, filename)
    if not os.path.exists(path):
        _bullets(slide, [f"[missing figure: {filename}]"],
                 left=left, top=top)
        return
    kwargs = {}
    if width is not None:
        kwargs['width'] = Inches(width)
    if height is not None:
        kwargs['height'] = Inches(height)
    slide.shapes.add_picture(path, Inches(left), Inches(top), **kwargs)


def _footer(slide, page: int, total: int):
    tb = slide.shapes.add_textbox(Inches(11.3), Inches(7.0),
                                  Inches(2.0), Inches(0.3))
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    run = p.add_run()
    run.text = f"{page} / {total}"
    run.font.size = Pt(10)
    run.font.color.rgb = GREY
    run.font.name = 'Calibri'

    tb2 = slide.shapes.add_textbox(Inches(0.4), Inches(7.0),
                                   Inches(10.0), Inches(0.3))
    p = tb2.text_frame.paragraphs[0]
    run = p.add_run()
    run.text = "GAN-based Synthetic NUMA Latency Data  ·  Қ. Умирбеков  ·  May 2026"
    run.font.size = Pt(10)
    run.font.color.rgb = GREY
    run.font.name = 'Calibri'


def _table(slide, headers: list[str], rows: list[list[str]], *,
           left: float, top: float, width: float, height: float,
           header_color: RGBColor = ACCENT,
           highlight_col: int | None = None,
           font_size: int = 13):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(
        n_rows, n_cols,
        Inches(left), Inches(top), Inches(width), Inches(height))
    table = tbl_shape.table
    for c, h in enumerate(headers):
        cell = table.cell(0, c)
        cell.fill.solid(); cell.fill.fore_color.rgb = header_color
        cell.text = ''
        tf = cell.text_frame
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = h
        run.font.bold = True
        run.font.size = Pt(font_size)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        run.font.name = 'Calibri'
    for r, row in enumerate(rows, start=1):
        for c, val in enumerate(row):
            cell = table.cell(r, c)
            cell.text = ''
            cell.fill.solid()
            cell.fill.fore_color.rgb = (
                RGBColor(0xFF, 0xFF, 0xFF) if r % 2 == 1
                else RGBColor(0xEC, 0xF0, 0xF5))
            tf = cell.text_frame
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT
            run = p.add_run()
            run.text = str(val)
            run.font.size = Pt(font_size)
            run.font.color.rgb = (
                ACCENT if highlight_col is not None and c == highlight_col
                else DARK)
            run.font.bold = (highlight_col is not None and c == highlight_col)
            run.font.name = 'Calibri'


# --------------------------------------------------------------------------- #
# Slides                                                                       #
# --------------------------------------------------------------------------- #

def slide_1_title(prs):
    slide = _blank_slide(prs)
    # big centred title
    tb = slide.shapes.add_textbox(Inches(0.8), Inches(2.0),
                                  Inches(11.7), Inches(2.2))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = ("GAN-based Synthetic Data Generation\n"
                "for NUMA Memory Latency Optimization Research")
    run.font.bold = True
    run.font.size = Pt(36); run.font.color.rgb = NAVY
    run.font.name = 'Calibri'

    tb2 = slide.shapes.add_textbox(Inches(0.8), Inches(4.5),
                                   Inches(11.7), Inches(2.0))
    tf2 = tb2.text_frame; tf2.word_wrap = True
    for line, size, color, bold in [
        ("Final Project — Master's program", 18, GREY, False),
        ("Course: Generative Adversarial Networks (GANs)", 16, GREY, False),
        ("", 8, GREY, False),
        ("Қайнар Умирбеков", 24, NAVY, True),
        ("", 8, GREY, False),
        ("May 2026", 14, GREY, False),
    ]:
        p = tf2.add_paragraph() if line != "Final Project — Master's program" else tf2.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = line
        run.font.size = Pt(size); run.font.color.rgb = color
        run.font.bold = bold; run.font.name = 'Calibri'


def slide_2_motivation(prs):
    slide = _blank_slide(prs)
    _title(slide, "Motivation & Problem")
    _subtitle(slide, "Why NUMA performance modelling needs synthetic data")
    _bullets(slide, [
        "NUMA systems: each CPU has fast local memory (~80 ns) and slow remote memory (~130 ns)",
        "Application performance depends on access pattern, thread count, working-set size and cache miss rate",
        "Real hardware profiling is expensive and limited to the available NUMA topologies",
        "Result: training corpora for NUMA performance models are biased and incomplete",
        "Idea: learn the joint distribution of NUMA metrics with a GAN and synthesise new realistic samples",
        "Goal of this project: identify the GAN variant that captures NUMA structure faithfully enough for downstream use",
    ])


def slide_3_dataset(prs):
    slide = _blank_slide(prs)
    _title(slide, "Dataset")
    _subtitle(slide, "15,000 synthetic NUMA samples · 9 features · 13-dim after preprocessing")

    _table(slide,
           headers=["Feature", "Type", "Range / values"],
           rows=[
               ["thread_node", "categorical", "{0, 1}"],
               ["memory_node", "categorical", "{0, 1}"],
               ["access_pattern", "categorical", "Sequential / Random / Strided"],
               ["num_threads", "numerical", "1 – 64"],
               ["read_write_ratio", "numerical", "0.0 – 1.0"],
               ["data_size_mb", "numerical", "1 – 1024"],
               ["cache_miss_rate", "numerical", "0 – 1 (derived)"],
               ["latency_ns", "numerical", "ns (target)"],
               ["bandwidth_MBps", "numerical", "MB/s"],
           ],
           left=0.55, top=1.6, width=7.5, height=4.3,
           font_size=12)

    tb = slide.shapes.add_textbox(Inches(8.3), Inches(1.6),
                                  Inches(4.7), Inches(5.0))
    tf = tb.text_frame; tf.word_wrap = True
    for i, (line, bold, color, size) in enumerate([
        ("Preprocessing", True, NAVY, 16),
        ("StandardScaler on 6 numerical columns", False, DARK, 13),
        ("OneHotEncoder on 3 categorical columns", False, DARK, 13),
        ("→ 13-dim feature vector", False, ACCENT, 13),
        ("80 / 20 split, seed = 42", False, DARK, 13),
        ("12,000 train · 3,000 test", False, DARK, 13),
        ("", False, DARK, 10),
        ("Key structural fact", True, NAVY, 16),
        ("Latency is bimodal: local mode ~125 ns, "
         "remote mode ~180 ns", False, DARK, 13),
        ("This bimodal structure is exactly what the "
         "GAN must reproduce", False, RED, 13),
    ]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(4)
        run = p.add_run(); run.text = line
        run.font.bold = bold; run.font.size = Pt(size)
        run.font.color.rgb = color; run.font.name = 'Calibri'


def slide_4_models(prs):
    slide = _blank_slide(prs)
    _title(slide, "Model Architectures")
    _subtitle(slide, "Same generator backbone — different loss + critic head")

    _table(slide,
           headers=["Component", "Vanilla GAN", "WGAN-GP"],
           rows=[
               ["Generator", "100 → 256 → 512 → 256 → 13",
                "100 → 256 → 512 → 256 → 13"],
               ["Generator activations", "BatchNorm + LeakyReLU(0.2), Tanh",
                "BatchNorm + LeakyReLU(0.2), Tanh"],
               ["D / Critic", "13 → 256 → 512 → 256 → 1 + Sigmoid",
                "13 → 256 → 512 → 256 → 1 (no Sigmoid)"],
               ["Loss", "BCE, label smoothing 0.9",
                "Wasserstein + Gradient Penalty (λ=10)"],
               ["Optimiser", "Adam, lr=2e-4, β=(0.5, 0.999)",
                "Adam, lr=1e-4, β=(0.0, 0.9)"],
               ["Updates / step", "1 D, 1 G", "5 C, 1 G (n_critic=5)"],
               ["Epochs / batch", "300 / 64", "300 / 64"],
           ],
           left=0.5, top=1.6, width=12.4, height=4.7,
           font_size=13)

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(6.3),
                                  Inches(12.4), Inches(0.6))
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = ("Key difference: BCE → vanishing gradients vs "
                "Wasserstein + GP → smooth, bounded gradients")
    run.font.size = Pt(14); run.font.italic = True
    run.font.color.rgb = ACCENT; run.font.name = 'Calibri'


def slide_5_training(prs):
    slide = _blank_slide(prs)
    _title(slide, "Training Process — Loss Curves")
    _subtitle(slide, "Stability is visible in the loss trajectories")
    _image(slide, 'gan_loss_curve.png',
           left=0.4, top=1.55, width=6.4)
    _image(slide, 'wgan_loss_curve.png',
           left=6.85, top=1.55, width=6.4)

    tb = slide.shapes.add_textbox(Inches(0.4), Inches(5.5),
                                  Inches(12.5), Inches(1.6))
    tf = tb.text_frame; tf.word_wrap = True
    for i, (label, color) in enumerate([
        ("Vanilla GAN — discriminator wins:", RED),
        ("D loss → 0.4–0.5  ·  G loss climbs to ≈4.8 and plateaus  →  vanishing gradients for G", DARK),
        ("", DARK),
        ("WGAN-GP — healthy adversarial balance:", GREEN),
        ("Critic ≈ −0.4, G ≈ −1.0 after epoch 50  ·  both curves remain responsive throughout", DARK),
    ]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        run = p.add_run(); run.text = label
        run.font.size = Pt(13); run.font.color.rgb = color
        run.font.name = 'Calibri'; run.font.bold = i in (0, 3)


def slide_6_exp1(prs):
    slide = _blank_slide(prs)
    _title(slide, "Experiment 1 — Baseline Comparison")
    _subtitle(slide, "GAN vs WGAN-GP, 300 epochs, identical training data")

    _table(slide,
           headers=["Metric", "Vanilla GAN", "WGAN-GP", "Reference"],
           rows=[
               ["TSTR R² on latency_ns (↑ better)",
                "0.4051", "0.7327", "0.9428 (TRTR)"],
               ["Correlation Frobenius distance (↓)",
                "3.109", "0.444", "0 (real)"],
               ["W1 — latency_ns (↓)", "0.300", "0.262", "—"],
               ["W1 — bandwidth_MBps (↓)", "0.531", "0.199", "—"],
               ["W1 — cache_miss_rate (↓)", "0.598", "0.199", "—"],
               ["W1 — access_pattern_Random (↓)", "0.479", "0.059", "—"],
           ],
           left=0.5, top=1.65, width=12.4, height=4.0,
           highlight_col=2,
           font_size=14)

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(5.9),
                                  Inches(12.4), Inches(1.2))
    tf = tb.text_frame; tf.word_wrap = True
    for i, (line, color, bold) in enumerate([
        ("Key insight: WGAN-GP is 81 % better on TSTR and 7× better on correlation preservation", ACCENT, True),
        ("WGAN-GP recovers ≈78 % of the predictive utility of real data; GAN only ≈43 %",
         DARK, False),
    ]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        run = p.add_run(); run.text = line
        run.font.size = Pt(14); run.font.color.rgb = color
        run.font.bold = bold; run.font.name = 'Calibri'


def slide_7_latency(prs):
    slide = _blank_slide(prs)
    _title(slide, "Latency Distribution — the headline result")
    _subtitle(slide, "WGAN-GP recovers the bimodal local/remote structure")
    _image(slide, 'latency_distribution_comparison.png',
           left=2.2, top=1.55, width=9.0)

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(5.7),
                                  Inches(12.4), Inches(1.5))
    tf = tb.text_frame; tf.word_wrap = True
    for i, (line, color, bold) in enumerate([
        ("Real: two distinct modes at ≈125 ns (local) and ≈180 ns (remote)",
         DARK, False),
        ("WGAN-GP: reproduces both modes with the correct inter-mode valley",
         GREEN, True),
        ("Vanilla GAN: collapses into a single broad mode — local/remote signal is lost",
         RED, True),
    ]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        run = p.add_run(); run.text = f"•  {line}"
        run.font.size = Pt(15); run.font.color.rgb = color
        run.font.bold = bold; run.font.name = 'Calibri'


def slide_8_exp2(prs):
    slide = _blank_slide(prs)
    _title(slide, "Experiment 2 — Latent Dimension Study (Vanilla GAN)")
    _subtitle(slide, "Mean per-feature Wasserstein-1 distance vs latent_dim")
    _image(slide, 'experiment2_latent_dim.png',
           left=0.4, top=1.55, width=8.6)

    _table(slide,
           headers=["latent_dim", "Mean W1"],
           rows=[
               ["50", "0.2888"],
               ["100", "0.2722"],
               ["200", "0.2737"],
           ],
           left=9.3, top=1.85, width=3.5, height=2.4,
           font_size=15,
           highlight_col=1)

    tb = slide.shapes.add_textbox(Inches(9.3), Inches(4.6),
                                  Inches(3.6), Inches(2.4))
    tf = tb.text_frame; tf.word_wrap = True
    for i, (line, bold, color) in enumerate([
        ("Conclusion", True, NAVY),
        ("latent_dim = 100 is optimal", False, ACCENT),
        ("50: under-parameterised", False, DARK),
        ("200: tied on average but degrades latency_ns and node one-hots",
         False, DARK),
    ]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(4)
        run = p.add_run(); run.text = line if i == 0 else f"•  {line}"
        run.font.size = Pt(14); run.font.color.rgb = color
        run.font.bold = bold; run.font.name = 'Calibri'


def slide_9_exp3(prs):
    slide = _blank_slide(prs)
    _title(slide, "Experiment 3 — Instance Noise Ablation (WGAN-GP)")
    _subtitle(slide, "Adding σ=0.1 noise to critic inputs — does it help?")
    _image(slide, 'experiment3_stability.png',
           left=0.4, top=1.55, width=8.6)

    _table(slide,
           headers=["Configuration", "Mean W1"],
           rows=[
               ["noise_off (standard)", "0.1698"],
               ["noise_on (σ=0.1)", "0.1810"],
           ],
           left=9.2, top=1.95, width=3.7, height=1.8,
           highlight_col=1,
           font_size=14)

    tb = slide.shapes.add_textbox(Inches(9.2), Inches(4.0),
                                  Inches(3.7), Inches(3.0))
    tf = tb.text_frame; tf.word_wrap = True
    for i, (line, bold, color) in enumerate([
        ("Conclusion", True, NAVY),
        ("noise_off wins on 12 / 13 features", False, GREEN),
        ("Gradient Penalty already enforces 1-Lipschitz — instance noise is redundant",
         False, DARK),
        ("Recommendation: do not add instance noise to WGAN-GP",
         False, ACCENT),
    ]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(4)
        run = p.add_run(); run.text = line if i == 0 else f"•  {line}"
        run.font.size = Pt(13); run.font.color.rgb = color
        run.font.bold = bold; run.font.name = 'Calibri'


def slide_10_correlations(prs):
    slide = _blank_slide(prs)
    _title(slide, "Correlation Analysis")
    _subtitle(slide, "WGAN-GP correlation matrix nearly matches the real one")
    _image(slide, 'correlation_heatmap_real.png',
           left=0.25, top=1.55, width=4.3)
    _image(slide, 'correlation_heatmap_gan.png',
           left=4.65, top=1.55, width=4.3)
    _image(slide, 'correlation_heatmap_wgan.png',
           left=9.05, top=1.55, width=4.3)

    labels = [("Real", 0.25), ("Vanilla GAN", 4.65), ("WGAN-GP", 9.05)]
    colors = [DARK, RED, GREEN]
    for (lbl, l), c in zip(labels, colors):
        tb = slide.shapes.add_textbox(Inches(l), Inches(5.55),
                                      Inches(4.3), Inches(0.4))
        p = tb.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run(); run.text = lbl
        run.font.size = Pt(14); run.font.bold = True
        run.font.color.rgb = c; run.font.name = 'Calibri'

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(6.0),
                                  Inches(12.4), Inches(1.0))
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = ("Frobenius distance to real: GAN = 3.109   "
                "WGAN-GP = 0.444   →  WGAN-GP preserves the joint "
                "dependency structure 7× more faithfully")
    run.font.size = Pt(14); run.font.italic = True
    run.font.color.rgb = ACCENT; run.font.name = 'Calibri'


def slide_11_summary(prs):
    slide = _blank_slide(prs)
    _title(slide, "Summary & Limitations")

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(1.4),
                                  Inches(12.3), Inches(0.5))
    p = tb.text_frame.paragraphs[0]
    run = p.add_run(); run.text = "Recommendation"
    run.font.bold = True; run.font.size = Pt(18); run.font.color.rgb = NAVY
    _bullets(slide, [
        "WGAN-GP is the recommended model for tabular NUMA data synthesis",
        "Optimal latent_dim = 100; no instance noise needed",
        "WGAN-GP recovers the bimodal local/remote latency structure and 78 % of TSTR utility",
    ], top=1.95, size=15, height=2.2)

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(4.15),
                                  Inches(12.3), Inches(0.5))
    p = tb.text_frame.paragraphs[0]
    run = p.add_run(); run.text = "Limitations"
    run.font.bold = True; run.font.size = Pt(18); run.font.color.rgb = NAVY
    _bullets(slide, [
        "No conditional generation — cannot request samples for a specific NUMA topology",
        "Source data is synthetic; downstream models must be re-validated on real benchmark traces",
        "WGAN-GP introduces a small spurious mode near 15,000 MB/s in the bandwidth marginal",
    ], top=4.7, size=15, height=2.2)


def slide_12_future(prs):
    slide = _blank_slide(prs)
    _title(slide, "Future Work")
    _subtitle(slide, "Three directions to extend this work")
    _bullets(slide, [
        "Modelling: CTGAN-style mode-specific normalisation to fix the bandwidth artefact",
        "Modelling: conditional GAN (CGAN) so users can request samples by access_pattern / NUMA topology",
        "Data: replace the physics-based seed with real LIKWID-instrumented benchmark traces",
        "Integration: augment the NUMA dissertation's thread-placement model with WGAN-GP samples",
        "Evaluation: measure end-to-end accuracy uplift of the downstream predictor on real workloads",
        "Extension: scale to richer hardware metrics (memory controller counters, energy)",
    ], size=16)

    # closing accent
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(6.5),
                                  Inches(12.4), Inches(0.5))
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = "Thank you — Questions?"
    run.font.size = Pt(18); run.font.bold = True
    run.font.color.rgb = NAVY; run.font.name = 'Calibri'


# --------------------------------------------------------------------------- #
# Build                                                                        #
# --------------------------------------------------------------------------- #

SLIDE_BUILDERS = [
    slide_1_title,
    slide_2_motivation,
    slide_3_dataset,
    slide_4_models,
    slide_5_training,
    slide_6_exp1,
    slide_7_latency,
    slide_8_exp2,
    slide_9_exp3,
    slide_10_correlations,
    slide_11_summary,
    slide_12_future,
]


def build(output_path: str) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    total = len(SLIDE_BUILDERS)
    for i, builder in enumerate(SLIDE_BUILDERS, start=1):
        builder(prs)
        if i > 1:  # skip footer on title slide
            _footer(prs.slides[-1], i, total)

    prs.save(output_path)
    print(f"Saved → {output_path}  ({total} slides)")


if __name__ == '__main__':
    build(os.path.join(PROJECT_ROOT, 'presentation_final.pptx'))
