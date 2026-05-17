# Генерация синтетических данных NUMA-латентности на основе GAN

Итоговый проект курса Generative Adversarial Networks (магистерская
программа). Репозиторий сопровождает магистерскую диссертацию по
**оптимизации производительности приложений в NUMA-системах (Non-Uniform
Memory Access)**.

Диссертации нужны большие объёмы реалистичных данных профилирования
обращений к памяти (латентность, пропускная способность, поведение кэша)
для обучения и оценки downstream-моделей производительности. Сбор таких
данных на реальном оборудовании дорог и ограничен доступными
топологиями машин. В работе реализованы две взаимодополняющие
порождающие модели:

| Модель | Тип | Функция потерь | Оптимизатор |
|--------|-----|----------------|-------------|
| Модель 1 | Vanilla GAN (baseline) | Binary Cross-Entropy (с label smoothing) | Adam, lr=2e-4, β=(0.5, 0.999) |
| Модель 2 | WGAN-GP | Wasserstein distance + Gradient Penalty (λ=10) | Adam, lr=1e-4, β=(0.0, 0.9), n_critic=5 |

Обе модели разделяют общий бэкбон генератора. Discriminator и critic
имеют одинаковые ширины слоёв, но различаются нормализацией, активациями
и выходной головой.

---

## 1. Связь с диссертацией

NUMA-системы разделяют память между несколькими сокетами / узлами;
латентность доступа зависит от того, обращается ли поток к **локальному**
или **удалённому** узлу, от выбранного шаблона доступа, от конкуренции
с соседними потоками и от частоты промахов кэша. Диссертация моделирует
эти эффекты, чтобы предсказывать оптимальное размещение потоков по
узлам для заданной нагрузки.

Такому предиктору нужен сбалансированный корпус по всем сочетаниям
`(thread_node, memory_node, access_pattern, num_threads, …)`. Реальные
трассы смещены в сторону того оборудования, к которому есть доступ у
экспериментатора. GAN-модели в этом репозитории обучаются совместному
распределению NUMA-метрик на меньшем стартовом корпусе и затем
синтезируют новые реалистичные сэмплы, чтобы выровнять обучающую
выборку.

---

## 2. Архитектуры Генератора и Дискриминатора

### Генератор (общий для обеих моделей)

```
z (latent_dim) → Linear → BatchNorm1d → LeakyReLU(0.2)  →  256
              → Linear → BatchNorm1d → LeakyReLU(0.2)  →  512
              → Linear → BatchNorm1d → LeakyReLU(0.2)  →  256
              → Linear                                  →  13
              → Tanh
```

`latent_dim` по умолчанию равен **100**; в Эксперименте 2 значения
**50 / 100 / 200** исследуются отдельно.

### Discriminator (Vanilla GAN)

```
x (13) → Linear → LeakyReLU(0.2) → Dropout(0.3)  →  256
       → Linear → LeakyReLU(0.2) → Dropout(0.3)  →  512
       → Linear → LeakyReLU(0.2) → Dropout(0.3)  →  256
       → Linear                                  →  1
       → Sigmoid
```

### Critic (WGAN-GP)

Те же ширины, но **без Sigmoid** и **без BatchNorm** (gradient penalty
обеспечивает условие Липшица на каждом сэмпле, а BatchNorm связывает
сэмплы между собой). Выход — скалярная оценка critic; функция потерь:
`E[C(fake)] − E[C(real)] + λ · GP`.

---

## 3. Датасет

Синтетический датасет NUMA-латентности, генерируемый скриптом
`src/generate_dataset.py`. 15 000 строк × 9 признаков:

| Признак | Тип | Описание |
|---------|-----|----------|
| `thread_node` | категориальный (0/1) | NUMA-узел, на котором выполняется поток |
| `memory_node` | категориальный (0/1) | NUMA-узел, на котором размещены данные |
| `access_pattern` | категориальный (Sequential / Random / Strided) | Шаблон доступа к памяти |
| `num_threads` | числовой [1, 64] | Число одновременно работающих потоков |
| `read_write_ratio` | числовой [0, 1] | Доля операций чтения |
| `data_size_mb` | числовой [1, 1024] | Размер рабочего множества (МБ) |
| `cache_miss_rate` | числовой [0, 1] | Вычисляется из шаблона и размера |
| `latency_ns` | числовой | Латентность обращения к памяти (целевая метрика) |
| `bandwidth_MBps` | числовой | Устойчивая пропускная способность |

Предобработка (`src/preprocess.py`):

* `StandardScaler` для 6 числовых признаков,
* `OneHotEncoder` для 3 категориальных (2 + 2 + 3 фиктивные колонки),

на выходе — **13-мерный** вектор признаков. Разбиение 80/20
(train: 12 000, test: 3 000). Seed = 42 во всех скриптах.

---

## 4. Установка

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Выбор устройства автоматический (`mps` → `cuda` → `cpu`) — поддержка
Apple Silicon и NVIDIA GPU из коробки.

---

## 5. Как запускать

```bash
# 1. Сгенерировать синтетический датасет (data/numa_latency_measurements.csv)
python src/generate_dataset.py

# 2. Предобработка (data/{train,test}_data.pkl + data/preprocessor.pkl)
python src/preprocess.py

# 3. Обучение. Единый скрипт поддерживает запуск отдельной модели
#    или одного из трёх упакованных экспериментов.
python src/train.py --experiment 1            # GAN + WGAN-GP, базовые настройки
python src/train.py --experiment 2            # GAN, исследование latent_dim (50/100/200)
python src/train.py --experiment 3            # WGAN-GP с/без instance noise
# или отдельно по моделям:
python src/train.py --model gan       --epochs 300
python src/train.py --model wgan_gp   --epochs 300

# 4. Оценка (MAE, Wasserstein-1, корреляции, TSTR с RandomForest)
python src/evaluate.py

# 5. Построить все графики
python src/visualize.py

# 6. Собрать отчёт и презентацию (EN + RU)
python src/build_report.py        # report_final.docx
python src/build_report_ru.py     # report_final_ru.docx
python src/build_slides.py        # presentation_final.pptx
python src/build_slides_ru.py     # presentation_final_ru.pptx
```

---

## 6. Справка по гиперпараметрам

| Параметр              | Vanilla GAN  | WGAN-GP            |
|-----------------------|--------------|--------------------|
| Эпохи                 | 300          | 300                |
| Размер батча          | 64           | 64                 |
| Latent dim            | 100          | 100                |
| Оптимизатор           | Adam         | Adam               |
| Learning rate         | 2 × 10⁻⁴     | 1 × 10⁻⁴           |
| `(β₁, β₂)`            | (0.5, 0.999) | (0.0, 0.9)         |
| Функция потерь        | BCE          | Wasserstein + GP   |
| Вес GP λ              | —            | 10                 |
| Label smoothing       | 0.9 (real)   | —                  |
| Critic-шагов на 1 G   | —            | 5                  |
| Сохранение чекпоинтов | каждые 50 эп | каждые 50 эп       |
| Random seed           | 42           | 42                 |

---

## 7. Эксперименты

### Эксперимент 1 — Базовое сравнение GAN vs WGAN-GP

Обе модели обучаются 300 эпох с указанными по умолчанию гиперпараметрами.
Сравнение по: траекториям функции потерь, расстояниям W1 по признакам,
сохранению структуры корреляций, TSTR R² для `latency_ns`.

### Эксперимент 2 — Размерность латентного пространства (GAN)

GAN переобучается при `latent_dim ∈ {50, 100, 200}`. Для каждого
значения расстояние Wasserstein-1 по признакам относительно реального
обучающего распределения записывается в
`results/experiment2_latent_dim.csv` и визуализируется в
`results/plots/experiment2_latent_dim.png`.

### Эксперимент 3 — Стабильность при instance noise (WGAN-GP)

WGAN-GP обучается с включённым и выключенным **instance noise** (гаусс,
σ = 0.1), добавляемым к реальным и сгенерированным батчам перед подачей
в critic. Кривые потерь и расстояния W1 по признакам сохраняются в
`results/experiment3_stability.csv` и визуализируются в
`results/plots/experiment3_stability.png`.

---

## 8. Сводка результатов

После запуска `evaluate.py` метрики сбрасываются в
`results/evaluation_metrics.json`, а сводная таблица выводится в stdout
(W1 по признакам для обеих моделей, расстояние Фробениуса между
корреляционными матрицами, TSTR R² на реальной тестовой выборке плюс
эталон TRTR).

### Основные числа (300 эпох, seed = 42)

| Метрика (меньше — лучше, если не указано иное)   | Vanilla GAN | WGAN-GP    | Верхняя граница |
|--------------------------------------------------|------------:|-----------:|----------------:|
| Расстояние Фробениуса корреляционных матриц      | **3.109**   | **0.444**  | 0               |
| TSTR R² для `latency_ns` (↑ лучше)               | **0.405**   | **0.733**  | 0.943 (TRTR)    |
| W1 — `latency_ns`                                | 0.300       | **0.262**  | —               |
| W1 — `bandwidth_MBps`                            | 0.531       | **0.199**  | —               |
| W1 — `cache_miss_rate`                           | 0.598       | **0.199**  | —               |
| W1 — `access_pattern_Random`                     | 0.479       | **0.059**  | —               |

WGAN-GP существенно лучше Vanilla GAN воспроизводит как маргинальные
распределения признаков, так и **совместную** структуру корреляций, и
сохраняет ≈78 % предсказательной полезности реальных данных.

### Эксперимент 2 — размерность латентного пространства (Vanilla GAN)

Средний W1 по признакам относительно реального распределения:

| `latent_dim` | Средний W1 |
|-------------:|-----------:|
| 50           | 0.289      |
| **100**      | **0.272**  |
| 200          | 0.274      |

`latent_dim = 100` — оптимум; 50 недопараметризован, а 200 даёт выигрыш
на нескольких признаках ценой ухудшения `latency_ns` и one-hot
индикаторов узлов.

### Эксперимент 3 — instance noise (WGAN-GP)

| Конфигурация                       | Средний W1 |
|------------------------------------|-----------:|
| **WGAN-GP, без instance noise**    | **0.170**  |
| WGAN-GP, σ=0.1 instance noise      | 0.181      |

Добавление instance noise (σ=0.1) к реальным и сгенерированным входам
**слегка ухудшает** результаты WGAN-GP — gradient penalty уже
обеспечивает 1-липшицевость critic, поэтому дополнительное возмущение
действует как избыточный сглаживающий приор и стирает детали. Это
ожидаемое поведение для WGAN-GP и согласуется с литературой: instance
noise — замена для градиентных ограничений Липшица, а не дополнение к
ним.

Все графики складываются в `results/plots/`:

| Файл | Содержание |
|------|------------|
| `gan_loss_curve.png`                  | Кривые потерь D и G (Vanilla GAN) |
| `wgan_loss_curve.png`                 | Кривые потерь critic и G (WGAN-GP) |
| `latency_distribution_comparison.png` | Гистограммы `latency_ns` — Real vs GAN vs WGAN-GP |
| `bandwidth_distribution_comparison.png` | Гистограммы `bandwidth_MBps` — Real vs GAN vs WGAN-GP |
| `correlation_heatmap_real.png`        | Матрица корреляций Пирсона — реальные данные |
| `correlation_heatmap_gan.png`         | Матрица корреляций Пирсона — сэмплы GAN |
| `correlation_heatmap_wgan.png`        | Матрица корреляций Пирсона — сэмплы WGAN-GP |
| `wasserstein_distances_bar.png`       | W1 по признакам, GAN vs WGAN-GP |
| `experiment2_latent_dim.png`          | W1 в зависимости от `latent_dim` |
| `experiment3_stability.png`           | Кривые потерь и W1 с/без instance noise |

---

## 9. Структура репозитория

```
final_project/
├── data/                                  # сгенерированный датасет + пиклы
│   ├── numa_latency_measurements.csv
│   ├── train_data.pkl
│   ├── test_data.pkl
│   └── preprocessor.pkl
├── models/                                # чекпоинты (по модели / по прогону)
│   ├── gan/
│   ├── wgan_gp/
│   ├── gan_latent_study/{latent50,latent100,latent200}/
│   └── wgan_gp_stability/{noise_off,noise_on}/
├── results/                               # потери, сэмплы, метрики
│   ├── gan_losses.csv
│   ├── wgan_gp_losses.csv
│   ├── gan_samples.npy
│   ├── wgan_gp_samples.npy
│   ├── experiment2_latent_dim.csv
│   ├── experiment3_stability.csv
│   ├── evaluation_metrics.json
│   └── plots/
├── notebooks/                             # опциональные исследовательские ноутбуки
├── src/
│   ├── generate_dataset.py
│   ├── preprocess.py
│   ├── gan_baseline.py
│   ├── wgan_gp.py
│   ├── train.py
│   ├── evaluate.py
│   ├── visualize.py
│   ├── build_report.py / build_report_ru.py
│   └── build_slides.py / build_slides_ru.py
├── report_final.docx       /  report_final_ru.docx
├── presentation_final.pptx /  presentation_final_ru.pptx
├── requirements.txt
└── README.md
```

> **Примечание о репозитории:** папки `data/` и `models/` не выкладываются
> в git (см. `.gitignore`) — они полностью регенерируются командами
> `python src/generate_dataset.py`, `python src/preprocess.py` и
> `python src/train.py`. На GitHub попадают исходники, отчёт, презентация,
> все графики и сводные CSV/JSON с метриками.
