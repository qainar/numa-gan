"""
Генерирует presentation_final_ru.pptx — 12 слайдов на русском языке
для защиты итогового проекта.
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
# Помощники                                                                   #
# --------------------------------------------------------------------------- #

def _blank_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = BG
    bg.line.fill.background()
    bg.shadow.inherit = False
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
        _bullets(slide, [f"[отсутствует иллюстрация: {filename}]"],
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
    run.text = ("Синтетические данные NUMA-латентности на основе GAN  ·  "
                "Қ. Умирбеков  ·  Май 2026")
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
# Слайды                                                                      #
# --------------------------------------------------------------------------- #

def slide_1_title(prs):
    slide = _blank_slide(prs)
    tb = slide.shapes.add_textbox(Inches(0.8), Inches(2.0),
                                  Inches(11.7), Inches(2.2))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = ("Генерация синтетических данных на основе GAN\n"
                "для исследования оптимизации латентности памяти "
                "в NUMA-системах")
    run.font.bold = True
    run.font.size = Pt(32); run.font.color.rgb = NAVY
    run.font.name = 'Calibri'

    tb2 = slide.shapes.add_textbox(Inches(0.8), Inches(4.6),
                                   Inches(11.7), Inches(2.0))
    tf2 = tb2.text_frame; tf2.word_wrap = True
    lines = [
        ("Итоговый проект — Магистерская программа", 18, GREY, False),
        ("Курс: Generative Adversarial Networks (GANs)", 16, GREY, False),
        ("", 8, GREY, False),
        ("Қайнар Умирбеков", 24, NAVY, True),
        ("", 8, GREY, False),
        ("Май 2026", 14, GREY, False),
    ]
    for i, (line, size, color, bold) in enumerate(lines):
        p = tf2.paragraphs[0] if i == 0 else tf2.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = line
        run.font.size = Pt(size); run.font.color.rgb = color
        run.font.bold = bold; run.font.name = 'Calibri'


def slide_2_motivation(prs):
    slide = _blank_slide(prs)
    _title(slide, "Мотивация и постановка задачи")
    _subtitle(slide,
              "Зачем моделированию производительности NUMA нужны "
              "синтетические данные")
    _bullets(slide, [
        "NUMA-системы: у каждого CPU есть быстрая локальная память "
        "(~80 нс) и медленная удалённая память (~130 нс)",
        "Производительность приложений зависит от шаблона доступа, "
        "числа потоков, размера рабочего множества и частоты "
        "промахов кэша",
        "Профилирование на реальном оборудовании дорого и ограничено "
        "доступными NUMA-топологиями",
        "Следствие: обучающие корпуса для моделей производительности "
        "NUMA смещены и неполны",
        "Идея: обучить GAN совместному распределению NUMA-метрик и "
        "генерировать новые реалистичные сэмплы",
        "Цель проекта: определить, какой вариант GAN достаточно точно "
        "улавливает структуру NUMA для применения downstream",
    ])


def slide_3_dataset(prs):
    slide = _blank_slide(prs)
    _title(slide, "Датасет")
    _subtitle(slide, "15 000 синтетических NUMA-сэмплов · 9 признаков · "
              "13-мерный вектор после предобработки")

    _table(slide,
           headers=["Признак", "Тип", "Диапазон / значения"],
           rows=[
               ["thread_node", "категориальный", "{0, 1}"],
               ["memory_node", "категориальный", "{0, 1}"],
               ["access_pattern", "категориальный",
                "Sequential / Random / Strided"],
               ["num_threads", "числовой", "1 – 64"],
               ["read_write_ratio", "числовой", "0.0 – 1.0"],
               ["data_size_mb", "числовой", "1 – 1024"],
               ["cache_miss_rate", "числовой", "0 – 1 (производный)"],
               ["latency_ns", "числовой", "нс (целевая)"],
               ["bandwidth_MBps", "числовой", "МБ/с"],
           ],
           left=0.55, top=1.6, width=7.5, height=4.3,
           font_size=12)

    tb = slide.shapes.add_textbox(Inches(8.3), Inches(1.6),
                                  Inches(4.7), Inches(5.0))
    tf = tb.text_frame; tf.word_wrap = True
    items = [
        ("Предобработка", True, NAVY, 16),
        ("StandardScaler на 6 числовых столбцах", False, DARK, 13),
        ("OneHotEncoder на 3 категориальных столбцах", False, DARK, 13),
        ("→ 13-мерный вектор признаков", False, ACCENT, 13),
        ("Разбиение 80 / 20, seed = 42", False, DARK, 13),
        ("12 000 train · 3 000 test", False, DARK, 13),
        ("", False, DARK, 10),
        ("Ключевой структурный факт", True, NAVY, 16),
        ("Латентность бимодальна: локальная мода ~125 нс, "
         "удалённая мода ~180 нс", False, DARK, 13),
        ("Именно эту бимодальную структуру и должна "
         "воспроизвести модель", False, RED, 13),
    ]
    for i, (line, bold, color, size) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(4)
        run = p.add_run(); run.text = line
        run.font.bold = bold; run.font.size = Pt(size)
        run.font.color.rgb = color; run.font.name = 'Calibri'


def slide_4_models(prs):
    slide = _blank_slide(prs)
    _title(slide, "Архитектуры моделей")
    _subtitle(slide,
              "Общий бэкбон генератора — различия в функции потерь и "
              "голове discriminator / critic")

    _table(slide,
           headers=["Компонент", "Vanilla GAN", "WGAN-GP"],
           rows=[
               ["Генератор", "100 → 256 → 512 → 256 → 13",
                "100 → 256 → 512 → 256 → 13"],
               ["Активации генератора", "BatchNorm + LeakyReLU(0.2), Tanh",
                "BatchNorm + LeakyReLU(0.2), Tanh"],
               ["D / Critic", "13 → 256 → 512 → 256 → 1 + Sigmoid",
                "13 → 256 → 512 → 256 → 1 (без Sigmoid)"],
               ["Функция потерь", "BCE, label smoothing 0.9",
                "Wasserstein + Gradient Penalty (λ=10)"],
               ["Оптимизатор", "Adam, lr=2e-4, β=(0.5, 0.999)",
                "Adam, lr=1e-4, β=(0.0, 0.9)"],
               ["Обновлений за шаг", "1 D, 1 G",
                "5 C, 1 G (n_critic=5)"],
               ["Эпох / батч", "300 / 64", "300 / 64"],
           ],
           left=0.5, top=1.6, width=12.4, height=4.7,
           font_size=13)

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(6.3),
                                  Inches(12.4), Inches(0.6))
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = ("Ключевое отличие: BCE → исчезающие градиенты vs "
                "Wasserstein + GP → плавные ограниченные градиенты")
    run.font.size = Pt(14); run.font.italic = True
    run.font.color.rgb = ACCENT; run.font.name = 'Calibri'


def slide_5_training(prs):
    slide = _blank_slide(prs)
    _title(slide, "Процесс обучения — кривые потерь")
    _subtitle(slide, "Стабильность видна по траекториям функций потерь")
    _image(slide, 'gan_loss_curve.png',
           left=0.4, top=1.55, width=6.4)
    _image(slide, 'wgan_loss_curve.png',
           left=6.85, top=1.55, width=6.4)

    tb = slide.shapes.add_textbox(Inches(0.4), Inches(5.5),
                                  Inches(12.5), Inches(1.6))
    tf = tb.text_frame; tf.word_wrap = True
    items = [
        ("Vanilla GAN — discriminator доминирует:", RED),
        ("D loss → 0.4–0.5  ·  G loss растёт до ≈4.8 и выходит на "
         "плато  →  исчезающие градиенты у G", DARK),
        ("", DARK),
        ("WGAN-GP — здоровый состязательный баланс:", GREEN),
        ("Critic ≈ −0.4, G ≈ −1.0 после 50-й эпохи  ·  обе кривые "
         "сохраняют взаимную чувствительность", DARK),
    ]
    for i, (label, color) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        run = p.add_run(); run.text = label
        run.font.size = Pt(13); run.font.color.rgb = color
        run.font.name = 'Calibri'; run.font.bold = i in (0, 3)


def slide_6_exp1(prs):
    slide = _blank_slide(prs)
    _title(slide, "Эксперимент 1 — Сравнение базовых моделей")
    _subtitle(slide,
              "GAN vs WGAN-GP, 300 эпох, одинаковые обучающие данные")

    _table(slide,
           headers=["Метрика", "Vanilla GAN", "WGAN-GP", "Эталон"],
           rows=[
               ["TSTR R² для latency_ns (↑ лучше)",
                "0.4051", "0.7327", "0.9428 (TRTR)"],
               ["Расстояние Фробениуса корреляций (↓)",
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
    items = [
        ("Ключевой вывод: WGAN-GP на 81 % лучше по TSTR и в 7 раз "
         "лучше по сохранению корреляций", ACCENT, True),
        ("WGAN-GP сохраняет ≈78 % предсказательной полезности "
         "реальных данных; GAN — только ≈43 %",
         DARK, False),
    ]
    for i, (line, color, bold) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        run = p.add_run(); run.text = line
        run.font.size = Pt(14); run.font.color.rgb = color
        run.font.bold = bold; run.font.name = 'Calibri'


def slide_7_latency(prs):
    slide = _blank_slide(prs)
    _title(slide, "Распределение латентности — главный результат")
    _subtitle(slide,
              "WGAN-GP восстанавливает бимодальную структуру "
              "локальной и удалённой латентности")
    _image(slide, 'latency_distribution_comparison.png',
           left=2.2, top=1.55, width=9.0)

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(5.7),
                                  Inches(12.4), Inches(1.5))
    tf = tb.text_frame; tf.word_wrap = True
    items = [
        ("Real: две чёткие моды на ≈125 нс (локально) и ≈180 нс "
         "(удалённо)", DARK, False),
        ("WGAN-GP: воспроизводит обе моды с корректной межмодовой "
         "ложбиной", GREEN, True),
        ("Vanilla GAN: коллапсирует в единую широкую моду — сигнал "
         "локально / удалённо теряется", RED, True),
    ]
    for i, (line, color, bold) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        run = p.add_run(); run.text = f"•  {line}"
        run.font.size = Pt(15); run.font.color.rgb = color
        run.font.bold = bold; run.font.name = 'Calibri'


def slide_8_exp2(prs):
    slide = _blank_slide(prs)
    _title(slide,
           "Эксперимент 2 — Размерность латентного пространства "
           "(Vanilla GAN)")
    _subtitle(slide,
              "Средний W1 по признакам в зависимости от latent_dim")
    _image(slide, 'experiment2_latent_dim.png',
           left=0.4, top=1.55, width=8.6)

    _table(slide,
           headers=["latent_dim", "Средний W1"],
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
    items = [
        ("Вывод", True, NAVY),
        ("latent_dim = 100 — оптимум", False, ACCENT),
        ("50: недопараметризован", False, DARK),
        ("200: средний результат тот же, но ухудшаются latency_ns "
         "и one-hot узлов", False, DARK),
    ]
    for i, (line, bold, color) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(4)
        run = p.add_run(); run.text = line if i == 0 else f"•  {line}"
        run.font.size = Pt(14); run.font.color.rgb = color
        run.font.bold = bold; run.font.name = 'Calibri'


def slide_9_exp3(prs):
    slide = _blank_slide(prs)
    _title(slide,
           "Эксперимент 3 — Абляция instance noise (WGAN-GP)")
    _subtitle(slide,
              "Добавление шума σ=0.1 на вход critic — даёт ли это "
              "выигрыш?")
    _image(slide, 'experiment3_stability.png',
           left=0.4, top=1.55, width=8.6)

    _table(slide,
           headers=["Конфигурация", "Средний W1"],
           rows=[
               ["noise_off (стандарт)", "0.1698"],
               ["noise_on (σ=0.1)", "0.1810"],
           ],
           left=9.2, top=1.95, width=3.7, height=1.8,
           highlight_col=1,
           font_size=14)

    tb = slide.shapes.add_textbox(Inches(9.2), Inches(4.0),
                                  Inches(3.7), Inches(3.0))
    tf = tb.text_frame; tf.word_wrap = True
    items = [
        ("Вывод", True, NAVY),
        ("noise_off лучше на 12 из 13 признаков", False, GREEN),
        ("Gradient Penalty уже обеспечивает 1-липшицевость — "
         "instance noise избыточен", False, DARK),
        ("Рекомендация: не добавлять instance noise в WGAN-GP",
         False, ACCENT),
    ]
    for i, (line, bold, color) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(4)
        run = p.add_run(); run.text = line if i == 0 else f"•  {line}"
        run.font.size = Pt(13); run.font.color.rgb = color
        run.font.bold = bold; run.font.name = 'Calibri'


def slide_10_correlations(prs):
    slide = _blank_slide(prs)
    _title(slide, "Анализ корреляций")
    _subtitle(slide,
              "Матрица корреляций WGAN-GP практически совпадает с "
              "реальной")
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
    run.text = ("Расстояние Фробениуса до реальной матрицы: "
                "GAN = 3.109   WGAN-GP = 0.444   →  WGAN-GP сохраняет "
                "совместную структуру зависимостей в 7 раз точнее")
    run.font.size = Pt(14); run.font.italic = True
    run.font.color.rgb = ACCENT; run.font.name = 'Calibri'


def slide_11_summary(prs):
    slide = _blank_slide(prs)
    _title(slide, "Итоги и ограничения")

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(1.4),
                                  Inches(12.3), Inches(0.5))
    p = tb.text_frame.paragraphs[0]
    run = p.add_run(); run.text = "Рекомендация"
    run.font.bold = True; run.font.size = Pt(18); run.font.color.rgb = NAVY
    _bullets(slide, [
        "WGAN-GP — рекомендуемая модель для синтеза табличных NUMA-данных",
        "Оптимальное значение latent_dim = 100; instance noise не нужен",
        "WGAN-GP восстанавливает бимодальную структуру локально / "
        "удалённо и 78 % полезности реальных данных по TSTR",
    ], top=1.95, size=15, height=2.2)

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(4.15),
                                  Inches(12.3), Inches(0.5))
    p = tb.text_frame.paragraphs[0]
    run = p.add_run(); run.text = "Ограничения"
    run.font.bold = True; run.font.size = Pt(18); run.font.color.rgb = NAVY
    _bullets(slide, [
        "Нет условной генерации — нельзя запросить сэмплы для "
        "конкретной NUMA-топологии",
        "Исходные данные синтетические; downstream-модели нужно "
        "перепроверять на реальных трассах бенчмарков",
        "WGAN-GP создаёт небольшую ложную моду около 15 000 МБ/с в "
        "распределении пропускной способности",
    ], top=4.7, size=15, height=2.2)


def slide_12_future(prs):
    slide = _blank_slide(prs)
    _title(slide, "Дальнейшая работа")
    _subtitle(slide, "Три направления развития")
    _bullets(slide, [
        "Моделирование: mode-specific normalization в стиле CTGAN — "
        "устранит артефакт WGAN-GP по пропускной способности",
        "Моделирование: условный GAN (CGAN) для запроса сэмплов по "
        "access_pattern / NUMA-топологии",
        "Данные: замена физического стартового корпуса на реальные "
        "трассы с LIKWID-инструментированием",
        "Интеграция: аугментация модели размещения потоков из "
        "магистерской диссертации сэмплами WGAN-GP",
        "Оценка: измерение прироста точности downstream-предиктора "
        "на реальных нагрузках",
        "Расширение: переход к более богатым аппаратным метрикам "
        "(счётчики контроллера памяти, энергопотребление)",
    ], size=16)

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(6.5),
                                  Inches(12.4), Inches(0.5))
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = "Спасибо за внимание — Вопросы?"
    run.font.size = Pt(18); run.font.bold = True
    run.font.color.rgb = NAVY; run.font.name = 'Calibri'


# --------------------------------------------------------------------------- #
# Сборка                                                                      #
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
        if i > 1:
            _footer(prs.slides[-1], i, total)

    prs.save(output_path)
    size_kb = os.path.getsize(output_path) / 1024
    print(f"Сохранено → {output_path}  ({total} слайдов)")
    print(f"Размер: {size_kb:.1f} КБ")


if __name__ == '__main__':
    build(os.path.join(PROJECT_ROOT, 'presentation_final_ru.pptx'))
