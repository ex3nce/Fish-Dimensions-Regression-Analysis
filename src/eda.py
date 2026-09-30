"""Воспроизводимый EDA. Запуск: python -m src.eda из корня проекта.

Все исследовательские статистики и графики вычисляются ТОЛЬКО по train.
Полный файл используется для фиксированных проверок контракта и защиты от дублей.
"""
from pathlib import Path
import base64
import hashlib
import json
import platform
import subprocess
import sys
from importlib.metadata import version
import os

# Кэш внутри проекта: не зависит от доступа к профилю пользователя.
_cache = Path(__file__).resolve().parents[1] / ".mplconfig"
_cache.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import markdown

from .data_checks import ROOT, NUMERIC, MEASUREMENTS, load_json, validate_contract, quality_table, split_groups, outlier_scores

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"
CONFIG = load_json("experiment.json")
SPECIES_ORDER = load_json("data-schema.json")["columns"]["Species"]["values"]
sns.set_theme(style="whitegrid", font="DejaVu Sans", palette="colorblind")


def table_md(frame):
    """Markdown без необязательной зависимости tabulate."""
    frame = frame.copy().fillna("—")
    def clean(x):
        if isinstance(x, float):
            return f"{x:.4f}"
        return str(x).replace("|", "/").replace("\n", " ")
    rows = ["| " + " | ".join(map(str, frame.columns)) + " |", "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    rows += ["| " + " | ".join(clean(x) for x in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join(rows)


def prepare_data():
    source = ROOT / "assets/data/Fish.csv"
    raw = pd.read_csv(source)
    assert not raw.empty and raw.columns.is_unique
    violations = validate_contract(raw)
    # Фиксированная политика: любое нарушение числового контракта — карантин.
    # Никакие средние/квантили полного файла для очистки не используются.
    quarantine_ids = sorted({i for e in violations for i in e["rows"]})
    valid = raw.drop(index=quarantine_ids).copy()
    assert validate_contract(valid) == []
    manifest, pairs = split_groups(valid, seed=CONFIG["seed"], tolerance=CONFIG["near_duplicate_tolerance_cm"],
        validation_fraction=CONFIG["validation_fraction"], test_fraction=CONFIG["test_fraction"])
    train_ids = manifest.loc[manifest.split.eq("train"), "row_id"]
    train = valid.loc[train_ids].copy()
    train["ApproxVolume"] = train.Length3 * train.Height * train.Width
    train["HeightLengthRatio"] = train.Height / train.Length3
    # Результат Weight / ApproxVolume — только диагностическая величина, НЕ вход модели.
    return {"raw": raw, "valid": valid, "quarantine": raw.loc[quarantine_ids], "violations": violations,
            "manifest": manifest, "pairs": pairs, "train": train,
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}


def analyze_outliers(train):
    rows, parameters = [], []
    for field in NUMERIC:
        scores, params = outlier_scores(train[field], CONFIG["iqr_multiplier"], CONFIG["mad_threshold"])
        parameters.append({"field": field, **params})
        for row_id, row in scores.loc[scores.iqr | scores.mad].iterrows():
            rows.append({"row_id": int(row_id), "Species": train.loc[row_id, "Species"], "field": field,
                         "value": float(row.value), "iqr": bool(row.iqr), "mad": bool(row.mad),
                         "robust_z": float(row.robust_z), "action": "оставить; проверить влияние в будущем эксперименте"})
    candidates = pd.DataFrame(rows, columns=["row_id", "Species", "field", "value", "iqr", "mad", "robust_z", "action"])
    # Дополнительная проверка внутри вида; глобальный размер не равен ошибке.
    species_rows = []
    for species, sub in train.groupby("Species"):
        scores, _ = outlier_scores(sub.Weight)
        for i, row in scores.loc[scores.iqr | scores.mad].iterrows():
            species_rows.append({"row_id": int(i), "Species": species, "Weight": float(row.value), "iqr": bool(row.iqr), "mad": bool(row.mad)})
    return candidates, pd.DataFrame(parameters), pd.DataFrame(species_rows, columns=["row_id", "Species", "Weight", "iqr", "mad"])


def analyze_hypotheses(train, manifest):
    result = train[["Weight", "Length3", "ApproxVolume", "HeightLengthRatio"]].corr(method="pearson")
    correlations = pd.DataFrame({"feature": ["Length3", "ApproxVolume"],
        "pearson_weight": [train[f].corr(train.Weight) for f in ["Length3", "ApproxVolume"]],
        "spearman_weight": [train[f].corr(train.Weight, method="spearman") for f in ["Length3", "ApproxVolume"]]})
    per_species = pd.DataFrame([{"Species": s, "n_train": len(sub),
        "pearson_volume_weight": sub.ApproxVolume.corr(sub.Weight),
        "median_height_length": sub.HeightLengthRatio.median()}
        for s, sub in train.groupby("Species")])
    # Bootstrap на уровне подозрительно зависимых групп, а не отдельных строк.
    groups = manifest.set_index("row_id").loc[train.index, "group_id"]
    group_ids = groups.unique()
    rng = np.random.default_rng(CONFIG["seed"])
    deltas = []
    for _ in range(CONFIG["bootstrap_repeats"]):
        sampled_groups = rng.choice(group_ids, size=len(group_ids), replace=True)
        ids = np.concatenate([groups.index[groups.eq(g)].to_numpy() for g in sampled_groups])
        sample = train.loc[ids]
        deltas.append(sample.ApproxVolume.corr(sample.Weight) - sample.Length3.corr(sample.Weight))
    delta_ci = np.quantile(deltas, [0.025, 0.975]).tolist()
    # Вторая гипотеза: у Bream больше относительная высота, чем у Perch.
    ratio_difference = train.loc[train.Species.eq("Bream"), "HeightLengthRatio"].median() - train.loc[train.Species.eq("Perch"), "HeightLengthRatio"].median()
    diffs = []
    for _ in range(CONFIG["bootstrap_repeats"]):
        medians = []
        for species in ["Bream", "Perch"]:
            sub = train.loc[train.Species.eq(species)]
            sg = groups.loc[sub.index]
            selected = rng.choice(sg.unique(), size=sg.nunique(), replace=True)
            ids = np.concatenate([sg.index[sg.eq(g)].to_numpy() for g in selected])
            medians.append(train.loc[ids, "HeightLengthRatio"].median())
        diffs.append(medians[0] - medians[1])
    return {"correlations": correlations, "per_species": per_species, "delta_ci": delta_ci,
            "delta": float(result.loc["ApproxVolume", "Weight"] - result.loc["Length3", "Weight"]),
            "ratio_difference": float(ratio_difference), "ratio_ci": np.quantile(diffs, [0.025, 0.975]).tolist()}


def make_figures(data, candidates):
    train = data["train"]
    FIGURES.mkdir(parents=True, exist_ok=True)
    names = []
    def save(fig, name):
        fig.savefig(FIGURES / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        names.append(name)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(train.Weight, bins=20, ax=axes[0])
    sns.histplot(np.log1p(train.Weight), bins=20, ax=axes[1])
    axes[0].set(xlabel="Масса, г", ylabel="Число рыб", title="Распределение массы: train")
    axes[1].set(xlabel="ln(1 + масса / 1 г), безразмерно", ylabel="Число рыб", title="Логарифмическое преобразование: train")
    fig.tight_layout()
    save(fig, "01-weight-distribution.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.countplot(data=train, x="Species", order=SPECIES_ORDER, ax=axes[0], color="#247ba0")
    sns.boxplot(data=train, x="Species", y="Weight", order=SPECIES_ORDER, ax=axes[1], color="#a8dadc")
    sns.stripplot(data=train, x="Species", y="Weight", order=SPECIES_ORDER, ax=axes[1], color="black", alpha=.35, jitter=False, size=3)
    for ax in axes:
        ax.tick_params(axis="x", rotation=30)
        ax.set_xlabel("Вид рыбы")
    axes[0].set(ylabel="Число рыб", title="Представленность видов: train")
    axes[1].set(ylabel="Масса, г", title="Масса по видам: train")
    fig.tight_layout()
    save(fig, "02-species.png")

    pair = sns.pairplot(train, vars=["Length3", "Height", "Width", "Weight"], hue="Species", hue_order=SPECIES_ORDER, diag_kind="hist", plot_kws={"alpha": .65, "s": 22}, height=2.1)
    labels = {"Weight": "Масса, г", "Length3": "Length3, см", "Height": "Высота, см", "Width": "Ширина, см"}
    for ax in pair.axes.flat:
        if ax is not None:
            if ax.get_xlabel() in labels: ax.set_xlabel(labels[ax.get_xlabel()])
            if ax.get_ylabel() in labels: ax.set_ylabel(labels[ax.get_ylabel()])
    pair.figure.suptitle("Парные зависимости размеров и массы (train)", y=1.03)
    save(pair.figure, "03-pairplot.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, method in zip(axes, ["pearson", "spearman"]):
        sns.heatmap(train[NUMERIC].corr(method=method), vmin=-1, vmax=1, annot=True, fmt=".2f", cmap="vlag", ax=ax, cbar_kws={"label": "Корреляция, безразмерно"})
        ax.set(title=f"Корреляции {method}: train", xlabel="Числовой признак", ylabel="Числовой признак")
    fig.tight_layout()
    save(fig, "04-correlations.png")

    metrics = {"Пропуски": int(data["raw"].isna().sum().sum()), "Полные дубликаты": int(data["raw"].duplicated().sum()), "Карантин": len(data["quarantine"]), "Близкие пары": len(data["pairs"])}
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(metrics.keys(), metrics.values(), color="#247ba0")
    ax.bar_label(bars)
    ax.set(title="Фиксированные проверки качества исходного файла", ylabel="Количество (строки / пары / ячейки)", xlabel="Проверка")
    ax.set_ylim(0, max(metrics.values())+1)
    ax.tick_params(axis="x", rotation=15)
    save(fig, "05-quality.png")

    scores, params = outlier_scores(train.Weight)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    sns.scatterplot(data=train.reset_index(names="row_id"), x="row_id", y="Weight", hue="Species", hue_order=SPECIES_ORDER, ax=ax, s=35)
    flagged = scores.index[scores.iqr | scores.mad]
    # Если глобальные пороги никого не нашли, аннотируем верхние три объекта для объяснения.
    label_ids = sorted(set(flagged) | set(train.Weight.nlargest(3).index))
    for offset, i in enumerate(label_ids):
        ax.annotate(str(i), (i, train.loc[i, "Weight"]), xytext=(5, 6+10*(offset % 2)), textcoords="offset points", fontsize=9)
    if 0 <= params["upper"] <= train.Weight.max()*1.5:
        ax.axhline(params["upper"], color="red", linestyle="--", label=f"IQR верх = {params['upper']:.1f} г")
    ax.set(title="Масса и подозрительные строки: train", xlabel="Исходный индекс строки (0-based)", ylabel="Масса, г")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
    save(fig, "06-outliers.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, field, label in [(axes[0], "Length3", "Length3, см"), (axes[1], "ApproxVolume", "Length3 × Height × Width, см³")]:
        sns.scatterplot(data=train, x=field, y="Weight", hue="Species", hue_order=SPECIES_ORDER, ax=ax, legend=ax is axes[1])
        ax.set(xlabel=label, ylabel="Масса, г", title="Гипотеза 1: длина" if ax is axes[0] else "Гипотеза 1: приближённый объём")
    axes[1].legend(bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    save(fig, "07-volume-hypothesis.png")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.boxplot(data=train, x="Species", y="HeightLengthRatio", order=SPECIES_ORDER, color="#a8dadc", ax=ax)
    sns.stripplot(data=train, x="Species", y="HeightLengthRatio", order=SPECIES_ORDER, color="black", alpha=.5, jitter=False, ax=ax, size=3)
    ax.set(title="Гипотеза 2: пропорции тела по видам (train)", xlabel="Вид рыбы", ylabel="Height / Length3, безразмерно")
    save(fig, "08-proportions.png")
    return names


def passport():
    meanings = {
        "Species": "Вид рыбы",
        "Weight": "Записанная масса",
        "Length1": "Vertical length по README; анатомические точки не описаны",
        "Length2": "Diagonal length по README; анатомические точки не описаны",
        "Length3": "Cross length по README; выбран как общая размерная мера",
        "Height": "Высота по README",
        "Width": "Diagonal width по README; протокол не описан",
    }
    rows = []
    schema = load_json("data-schema.json")
    for field, spec in schema["columns"].items():
        rows.append({"Поле": field, "Смысл": meanings[field], "Тип": "категория" if field == "Species" else "вещественный",
            "Единицы": spec["unit"] or "—", "Роль": "цель" if field == "Weight" else "признак",
            "Пропуски": "не допускаются контрактом", "Диапазон": ", ".join(spec["values"]) if field == "Species" else f"0 < x ≤ {spec['max']}",
            "Проверка": "словарь, отсутствие пробелов" if field == "Species" else "конечность, диапазон, согласованность размеров",
            "Источник": "README исходного коммита; CSV"})
    return pd.DataFrame(rows)


def write_report(data, candidates, thresholds, species_outliers, hypotheses, figures):
    REPORTS.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    train, raw, manifest = data["train"], data["raw"], data["manifest"]
    split_counts = pd.crosstab(manifest.Species, manifest.split).reindex(columns=["train", "validation", "test"])
    passport_df = passport()
    species_quality = train.Species.value_counts().rename_axis("Species").reset_index(name="n_train")
    species_quality["share_train"] = species_quality.n_train / len(train)
    species_quality["rare_train"] = species_quality.n_train < CONFIG["rare_species_count"]
    tables = {"quality": quality_table(raw).reset_index(names="field"), "passport": passport_df, "species-quality": species_quality,
              "split-counts": split_counts.reset_index(), "split-manifest": manifest,
              "near-duplicates": data["pairs"], "outliers": candidates, "outlier-thresholds": thresholds,
              "within-species-outliers": species_outliers, "hypothesis-correlations": hypotheses["correlations"],
              "hypothesis-by-species": hypotheses["per_species"], "train-description": train[NUMERIC].describe().T.reset_index(names="field")}
    for name, frame in tables.items():
        frame.to_csv(TABLES / f"{name}.csv", index=False, encoding="utf-8-sig")
    # Не экспортируем значения закрытого теста, только идентификаторы разбиения.
    unit_notes = "Единицы подтверждены README закреплённого репозитория и подписями его интерфейса: масса в г, размеры в см. В общей инструкции мм приведены только в мини-примере; это не единицы данного CSV. README называет размеры int, но CSV содержит дробные значения, поэтому фактический тип float. Первичный протокол и калибровка не доступны; анатомические определения длин не уточняются догадкой."
    before = len(raw)
    ratio = train.Species.value_counts()
    candidate_ids = sorted(set(candidates.row_id)) if len(candidates) else []
    weight_threshold = thresholds.set_index("field").loc["Weight"]
    examples = []
    if len(data["quarantine"]):
        for i, row in data["quarantine"].iterrows():
            examples.append({"Строка": int(i), "Проблема": f"{row.Species}: Weight={row.Weight:g} г при положительных размерах", "Решение": "карантин до split; исходный CSV сохранён", "Причина": "нулевая масса физически недостоверна; значение не выдумываем"})
    for pair in data["pairs"].itertuples():
        examples.append({"Строка": f"{pair.row_a}, {pair.row_b}", "Проблема": f"один вид; разница размеров ≤ {pair.max_delta_cm:.4f} см", "Решение": "одна группа в split; строки сохранены", "Причина": "возможные зависимые измерения; тождество рыб не установлено"})
    for i in train.Weight.nlargest(3).index:
        row = train.loc[i]
        examples.append({"Строка": int(i), "Проблема": f"крупная рыба {row.Species}, {row.Weight:g} г", "Решение": "оставить; проверить чувствительность будущей модели", "Причина": "положительные согласованные измерения; крайнее значение не доказывает ошибку"})
    examples_df = pd.DataFrame(examples)
    examples_df.to_csv(TABLES / "anomaly-decisions.csv", index=False, encoding="utf-8-sig")
    captions = {
      "01-weight-distribution.png": f"В train среднее {train.Weight.mean():.2f} г, медиана {train.Weight.median():.2f} г, асимметрия {train.Weight.skew():.2f}. Крупные рыбы растягивают правый хвост; log1p делает малые массы различимыми. Преобразование показано для анализа, а не выбрано по тесту.",
      "02-species.png": f"В train наибольшая группа {ratio.idxmax()} ({ratio.max()}), наименьшая {ratio.idxmin()} ({ratio.min()}). Общая статистика массы смешивает разные виды; редкие группы нельзя оценивать только усреднённым результатом. Все точки редких видов показаны поверх boxplot.",
      "03-pairplot.png": "Размеры и масса связаны, но зависимость массы от линейных размеров имеет кривизну. Цвет показывает различия видов. Нельзя переносить корреляцию всей смеси на каждый вид без отдельной проверки.",
      "04-correlations.png": f"Корреляция Length1–Length2 = {train.Length1.corr(train.Length2):.4f}. Длины сильно избыточны для линейной модели, но признаки не удаляются автоматически. Pearson отражает линейную связь; Spearman ранговую монотонную. Ни один коэффициент не доказывает причинность.",
      "05-quality.png": f"Исходный файл: {before} строк, {raw.isna().sum().sum()} пустых ячеек, {raw.duplicated().sum()} полных дубликатов. Карантин: {len(data['quarantine'])}. Подозрительных близких пар: {len(data['pairs'])}. Нулевое число пропусков не означает отсутствие ошибки кодирования: нулевая масса может быть неизвестным кодом отсутствия.",
      "06-outliers.png": f"Глобальная верхняя IQR-граница массы = {weight_threshold['upper']:.2f} г; MAD = {weight_threshold['mad']:.2f} г. Подписи — исходные 0-based индексы. IQR и MAD сравниваются по всем числовым признакам в таблице; дополнительные оценки внутри вида показывают зависимость определения выброса от состава группы.",
      "07-volume-hypothesis.png": f"Pearson для объёма = {hypotheses['correlations'].iloc[1].pearson_weight:.4f}, для Length3 = {hypotheses['correlations'].iloc[0].pearson_weight:.4f}. Разность = {hypotheses['delta']:.4f}; групповой bootstrap 95% интервал [{hypotheses['delta_ci'][0]:.4f}; {hypotheses['delta_ci'][1]:.4f}]. Это исследовательская поддержка физической гипотезы, а не тестовая точность модели.",
      "08-proportions.png": f"Разность медиан Height/Length3 между Bream и Perch = {hypotheses['ratio_difference']:.4f}; групповой bootstrap 95% интервал [{hypotheses['ratio_ci'][0]:.4f}; {hypotheses['ratio_ci'][1]:.4f}]. Различия пропорций поддерживают полезность вида и относительной высоты. Вывод описательный, ограничен рыночной выборкой.",
    }
    figure_sections = "\n\n".join(f"### {i+1}. {name}\n\n![{name}](figures/{name})\n\n{captions[name]}" for i, name in enumerate(figures))
    leakage = pd.DataFrame([
        ["Статистики всей таблицы", "Imputer/scaler/IQR подстроены по test", "fit только на train; применение без перенастройки"],
        ["Повторы и близкие строки", "Размеры одной рыбы в разных частях", "группы по размерам и виду, tolerance 0.1 см"],
        ["Идентификатор", "Модель запоминает индекс или порядок", "row_id/group_id не входят в X"],
        ["Постфактум измерение", "Признак доступен лишь после известной массы", "проверить момент доступности; исключить поле"],
        ["Подбор по тесту", "Выбор модели/признаков по test", "test закрыт до финальной оценки"],
        ["Цель в новом признаке", "Weight участвует в X", "объём и отношение используют только размеры"],
        ["Скрытые группы", "Одна партия или ферма пересекает части", "получить метаданные и пересоздать group split"],
        ["Авторская OLS", "Обучение на всём файле", "проверка запуска отдельно; R² не заявляем как тестовый"],
    ], columns=["Канал", "Риск", "Защита"])
    text = f"""# Лабораторная №1: FishGrow — исследовательский анализ данных

Автор: Владислав Р., группа 22205. Ветка: `lab/01-eda`.

## 1. Постановка и критерии

Будущая задача — регрессия массы рыбы по размерам и виду. Здесь выполнен EDA до обучения собственной модели.
Критерии: паспорт, автоматические проверки, графики с выводами, IQR/MAD, две гипотезы, разбиение и утечки.
Код: `src/eda.py`, `src/data_checks.py`; собственный блокнот: `notebooks/01-eda.ipynb`.

## 2. Источник, окружение и исходное приложение

Источник проекта: https://github.com/tylerrussin/Fish-Dimensions-Regression-Analysis
Исходный коммит: `1f65547b63c3043e2dcfff0c6435afa993331d4e`.
Файл: `assets/data/Fish.csv`; SHA256: `{data['sha256']}`.
README связывает данные с Aung Pyae, Fish Market: https://www.kaggle.com/datasets/aungpyaeap/fish-market .
Проверить первичную страницу Kaggle в этой сессии не удалось. LICENSE проекта — MIT; отдельная лицензия данных
в репозитории не указана. Сохранена исходная поставка без отдельной перепубликации набора.
Python {platform.python_version()}, ОС {platform.system()} {platform.release()}, seed={CONFIG['seed']}.
Окружение: `requirements-course.txt`, полная фиксация `requirements-course-lock.txt`.
Исходные несовместимости и проверка run.py: `reports/baseline.md`, `reports/baseline-result.json`.
Исходная OLS обучается на всех строках и не является честной контрольной моделью для этого EDA.

## 3. Паспорт данных

{unit_notes}

{table_md(passport_df)}

Верхние границы схемы — контракт конкретной учебной поставки, а не биологические максимумы.
Инженерные отношения Length1 ≤ Length2 ≤ Length3 и Height,Width < Length3 соответствуют текущим данным,
но анатомический протокол не восстановлен. Нарушение требует расследования, а не молчаливой коррекции.
Пропуски контрактом не допускаются; при новой выгрузке причина каждого пропуска исследуется отдельно.
Одна строка предполагается измерением рыбы. Идентификаторов рыбы, партии, фермы и времени нет,
поэтому истинная независимость строк не доказана. row_id — индекс для трассировки, не входной признак.

## 4. Проверки качества и решения

{table_md(tables['quality'])}

Диагностика всего файла проводится только фиксированной схемой до исследовательского анализа.
{before} исходных строк; {len(data['valid'])} после карантина. Полные дубликаты: {raw.duplicated().sum()}.
Неуникальные геометрии и близкие пары проверены без Weight. Существующие CSV и значения не перезаписаны.
Пропусков нет, поэтому заполнение пропусков не выполнялось; механизм MCAR/MAR/MNAR по отсутствующим пропускам не определяется.
Weight=0 — недостоверная цель; исправления по источнику нет, поэтому строка исключена из моделирующих частей.
Поля с высокой уникальностью отмечены таблицей unique: непрерывный размер может быть почти уникальным,
но высокая уникальность сама по себе не доказывает идентификатор или утечку.
Идентификаторы в исходной схеме отсутствуют, проверка их дубликатов неприменима; row_id уникален по определению.
Категории проверены фиксированным словарём, неожиданные написания и пробелы вызывают нарушение контракта.
Редкость на train определена как n < {CONFIG['rare_species_count']}:

{table_md(species_quality)}

{table_md(examples_df)}

Индексы 0-based; строка CSV с заголовком имеет номер row_id + 2.
Для каждой статистически подозрительной строки решение сохранено в `tables/outliers.csv`.

## 5. Разбиение до моделирования

Правило: фиксированный seed=42, группы связности по виду и всем пяти размерам при разнице ≤ 0.1 см.
Это защита от точных и почти одинаковых измерений, а не утверждение об одинаковой рыбе.
Порог 0.1 см выбран заранее как инженерная проверка, не по тестовой метрике.
Внутри каждого вида группы перемешаны и примерно 15% выделены в test, 15% в validation, остальные в train.
Из-за малого числа групп проценты приблизительны. Минимум одна группа каждого вида в каждой части.
Фактические количества: train={manifest.split.eq('train').sum()}, validation={manifest.split.eq('validation').sum()}, test={manifest.split.eq('test').sum()}.
Группы не пересекаются, все допустимые строки покрыты; проверки реализованы в tests.

{table_md(tables['split-counts'])}

Таблица содержит лишь численности видов; массы validation/test не исследуются и не отображаются.
Графики и гипотезы используют только train. Предобработка будущей модели будет обучаться на train;
validation — для выбора конфигурации, test — однократно после фиксации решения.
Скрытые партии/фермы неизвестны: при получении этих метаданных разбиение следует пересоздать.

## 6. Визуализации и интерпретации

{figure_sections}

## 7. IQR и MAD

IQR = Q3 − Q1; границы [Q1 − 1.5 IQR; Q3 + 1.5 IQR].
MAD = median(|x − median(x)|); z = 0.6745 (x − median(x)) / MAD.
Порог |z| > {CONFIG['mad_threshold']} — выбранная распространённая эвристика, не физический закон.
При MAD=0 z оставляется неопределённым; это покрыто тестом. Пороги оцениваются только на train.

{table_md(thresholds)}

Подозрительные row_id по любому числовому полю: {candidate_ids}.

{table_md(candidates)}

Сравнение объединённых по всем признакам списков строк:
IQR={sorted(set(candidates.loc[candidates.iqr, 'row_id']))}, MAD={sorted(set(candidates.loc[candidates.mad, 'row_id']))},
оба метода={sorted(set(candidates.loc[candidates.iqr, 'row_id']) & set(candidates.loc[candidates.mad, 'row_id']))},
только IQR={sorted(set(candidates.loc[candidates.iqr, 'row_id']) - set(candidates.loc[candidates.mad, 'row_id']))},
только MAD={sorted(set(candidates.loc[candidates.mad, 'row_id']) - set(candidates.loc[candidates.iqr, 'row_id']))}.
Полный поэлементный список строка-признак находится в таблице выше.
Оценки массы внутри вида:

{table_md(species_outliers)}

Крупные рыбы сохранены: статистическая необычность не равна ошибке измерения.
Удаление/винзоризация сейчас не выполнены. В будущем сравнить модели с сохранением и флагами на validation.
Крайние значения цели не являются входными флагами при реальном предсказании: Weight ещё неизвестен.

## 8. Две проверяемые гипотезы

H1: Length3 × Height × Width связан с массой сильнее одной Length3 по линейной корреляции.
Это размерная оценка см³, а не точный объём тела или оценка плотности воды.
Длина Length3 выбрана как общая cross length из README; форма тела и протокол измерений ограничивают интерпретацию.

{table_md(hypotheses['correlations'])}

{table_md(hypotheses['per_species'])}

Разность корреляций {hypotheses['delta']:.4f}; 95% групповой bootstrap-интервал
[{hypotheses['delta_ci'][0]:.4f}; {hypotheses['delta_ci'][1]:.4f}].
{'На train интервал выше нуля: данные поддерживают H1.' if hypotheses['delta_ci'][0] > 0 else 'Интервал включает ноль: убедительного превосходства объёма не установлено.'}
Bootstrap: {CONFIG['bootstrap_repeats']} повторов, seed=42, ресэмплинг групп с возвращением.
Интервал исследовательский; перенос на другие рынки и виды не доказан.

H2: медиана Height/Length3 у Bream больше, чем у Perch.
Разность медиан {hypotheses['ratio_difference']:.4f}; 95% групповой bootstrap-интервал
[{hypotheses['ratio_ci'][0]:.4f}; {hypotheses['ratio_ci'][1]:.4f}].
{'Интервал выше нуля: данные train поддерживают H2.' if hypotheses['ratio_ci'][0] > 0 else 'Поддержка H2 ограничена; интервал не отделён от нуля.'}
Новые входные признаки используют только размеры. Значения Weight в формулах X не используются.

Species предлагается кодировать OneHotEncoder(handle_unknown='ignore'), fit только на train.
Неизвестный вид даст нулевые индикаторы; это техническая устойчивость, а не доказательство точности для нового вида.
Такой случай нужно регистрировать как выход за область известной выборки.
Мультиколлинеарность длин может сделать коэффициенты OLS нестабильными. Сравнить сокращённый набор,
регуляризацию и объём на validation; автоматическое удаление по единственному порогу не выполнено.

## 9. Каналы утечки

{table_md(leakage)}

## 10. Конфигурации и результаты

| Сценарий | Данные | Параметры | Результат |
| --- | --- | --- | --- |
| Исходное приложение | весь CSV | исходная OLS | только проверка работоспособности, не тестовое качество |
| Контракт | исходный CSV | schema v1.0 | карантин {len(data['quarantine'])} строк |
| EDA | только train | seed 42, IQR 1.5, MAD 3.5 | {len(candidates)} пар строка-признак отмечено |
| H1 | только train | групповой bootstrap 1000 | Δr={hypotheses['delta']:.4f} |
| H2 | только train | групповой bootstrap 1000 | Δmedian={hypotheses['ratio_difference']:.4f} |

## 11. Выводы, ограничения и следующий эксперимент

Данные допускают подготовку регрессии после карантина физически неверной цели.
Найдены возможные зависимые измерения, предусмотрены группировка и закрытый test.
Размерные преобразования и относительная высота получили исследовательскую проверку на train.
Набор мал, редкие виды имеют мало независимых наблюдений; география, время, пол и возраст рыб неизвестны.
Выборка рыбного рынка не гарантирует перенос на дикую популяцию или новую ферму.
Никакая тестовая метрика собственной модели в этой лабораторной не заявляется.
Следующий эксперимент: одинаковый split, baseline median/линейная модель, затем объём + вид;
сравнить MAE, RMSE и ошибки по видам на validation. Test открыть только после выбора конфигурации.

## 12. Дополнительное задание

Автоматический автономный HTML: `reports/lab01-report.html`, генерируется из результатов анализа;
изображения встроены base64 и не требуют сети. Формальная схема: `configs/data-schema.json`.
Метаданные единиц: `configs/data-metadata.json`. Тесты изменяют cm на mm, умножают длину на 10,
задают массу 2500 г и проверяют обнаружение нарушений. CSV сам по себе не содержит единицы;
скрытую смену единиц нельзя гарантированно обнаружить, если все значения остаются в допустимом диапазоне.
Поэтому проверки диапазона дополняют, но не заменяют контракт единиц и происхождение данных.

## 13. Воспроизведение и использование ИИ

Из корня: `python -m src.eda`, `python -m pytest -q`, `python scripts/execute_notebook.py`.
Полная инструкция в README. Код и документы подготовлены с помощью Codex по запросу автора
«выполнить лабораторную, дополнительное задание и объяснить решение для защиты».
Приняты: модульный EDA, группировка близких измерений, карантин, bootstrap и HTML.
Отклонены: угадывание единиц по мини-примеру; объявление in-sample R² тестовой точностью;
автоматическое удаление крупных рыб. Проверка: тесты, исполнение блокнота, запуск приложения,
визуальный просмотр графиков. Риски ИИ: ошибочные API и интерпретации; источники и поведение проверены.
Подробности: `reports/ai-usage.md`, журнал `reports/decisions.md`.

Удалённый личный репозиторий, Pull Request и независимое рецензирование не выполнены.
Локальные коммиты отражают реальные этапы; описание для будущего PR подготовлено отдельно.
"""
    (REPORTS / "lab01-report.md").write_text(text, encoding="utf-8")
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    for name in figures:
        encoded = base64.b64encode((FIGURES / name).read_bytes()).decode()
        body = body.replace(f'figures/{name}', f'data:image/png;base64,{encoded}')
    html = '<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>FishGrow — лабораторная №1</title><style>body{font:16px/1.6 system-ui,sans-serif;max-width:1120px;margin:32px auto;padding:0 24px;color:#18303b}h1,h2{color:#126782}h2{margin-top:2em;border-bottom:1px solid #ddd}img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%;display:block;overflow-x:auto;font-size:13px}th,td{border:1px solid #ccd6db;padding:8px;vertical-align:top}th{background:#edf5f7}code{background:#f0f3f4;padding:2px 4px}a{color:#126782}@media print{body{margin:0}h2{break-after:avoid}img{break-inside:avoid}}</style><body>' + body + '</body></html>'
    (REPORTS / "lab01-report.html").write_text(html, encoding="utf-8")
    summary = {"raw_rows": len(raw), "quarantine_rows": data["quarantine"].index.tolist(), "train_rows": len(train),
        "split_counts": manifest.split.value_counts().to_dict(), "sha256": data["sha256"], "figures": figures,
        "h1_delta": hypotheses["delta"], "h1_ci": hypotheses["delta_ci"], "h2_delta": hypotheses["ratio_difference"],
        "h2_ci": hypotheses["ratio_ci"], "seed": CONFIG["seed"], "test_opened": False}
    (REPORTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    environment = {"python": sys.version, "os": platform.platform(), "packages": {p: version(p) for p in ["pandas", "numpy", "matplotlib", "seaborn", "scikit-learn", "dash", "statsmodels", "nbclient"]}}
    (REPORTS / "environment.json").write_text(json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary, captions


def run_analysis():
    data = prepare_data()
    candidates, thresholds, species_outliers = analyze_outliers(data["train"])
    hypotheses = analyze_hypotheses(data["train"], data["manifest"])
    figures = make_figures(data, candidates)
    summary, captions = write_report(data, candidates, thresholds, species_outliers, hypotheses, figures)
    return {"data": data, "candidates": candidates, "thresholds": thresholds, "species_outliers": species_outliers,
        "hypotheses": hypotheses, "figures": figures, "summary": summary, "captions": captions}


if __name__ == "__main__":
    result = run_analysis()
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
