"""Формальный контракт, диагностика качества и группировка измерений."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MEASUREMENTS = ["Length1", "Length2", "Length3", "Height", "Width"]
NUMERIC = ["Weight", *MEASUREMENTS]


def load_json(name):
    return json.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))


def validate_contract(df, metadata=None, schema=None):
    """Возвращает нарушения; никогда не исправляет значения молча."""
    schema = schema or load_json("data-schema.json")
    metadata = metadata or load_json("data-metadata.json")
    errors = []
    expected = list(schema["columns"])
    if df.empty:
        errors.append({"field": "table", "rule": "nonempty", "rows": []})
    if list(df.columns) != expected or not df.columns.is_unique:
        errors.append({"field": "table", "rule": "columns", "rows": []})
        return errors
    for name, spec in schema["columns"].items():
        if metadata.get("units", {}).get(name, "MISSING") != spec["unit"]:
            errors.append({"field": name, "rule": "unit", "rows": []})
        values = df[name]
        if not spec["nullable"] and values.isna().any():
            errors.append({"field": name, "rule": "missing", "rows": values.index[values.isna()].tolist()})
        if spec["type"] == "number":
            if not pd.api.types.is_numeric_dtype(values):
                errors.append({"field": name, "rule": "dtype", "rows": []})
                continue
            bad = ~np.isfinite(values) | (values <= spec["min_exclusive"]) | (values > spec["max"])
        else:
            bad = ~values.isin(spec["values"])
        if bad.any():
            errors.append({"field": name, "rule": "range_or_category", "rows": values.index[bad].tolist()})
    if all(pd.api.types.is_numeric_dtype(df[c]) for c in MEASUREMENTS):
        good = (df.Length1 <= df.Length2) & (df.Length2 <= df.Length3) & (df.Height < df.Length3) & (df.Width < df.Length3)
        if (~good).any():
            errors.append({"field": "geometry", "rule": "relations", "rows": df.index[~good].tolist()})
    return errors


def quality_table(df):
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "unique": df.nunique(dropna=False),
        "infinite": [int(np.isinf(df[c]).sum()) if pd.api.types.is_numeric_dtype(df[c]) else 0 for c in df],
    })


def near_groups(df, tolerance=0.1):
    """Компоненты связности по виду и размерам. Weight не используется.

    Пара подозрительна, если ВСЕ пять размеров отличаются не более tolerance cm.
    Транзитивные компоненты держим в одной части для защиты от дублей.
    Это консервативная группа, не доказательство одинаковой рыбы.
    """
    parent = {int(i): int(i) for i in df.index}
    pairs = []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _, species_df in df.groupby("Species", sort=True):
        ids = species_df.index.tolist()
        x = species_df[MEASUREMENTS].to_numpy(float)
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                delta = np.abs(x[a] - x[b])
                if np.all(delta <= tolerance + 1e-12):
                    i, j = int(ids[a]), int(ids[b])
                    pairs.append({"row_a": i, "row_b": j, "max_delta_cm": float(delta.max()), "exact_geometry": bool(np.all(delta == 0))})
                    ra, rb = find(i), find(j)
                    parent[max(ra, rb)] = min(ra, rb)
    return pd.Series({i: find(i) for i in df.index}, name="group_id"), pd.DataFrame(pairs, columns=["row_a", "row_b", "max_delta_cm", "exact_geometry"])


def split_groups(df, seed=42, tolerance=0.1, validation_fraction=0.15, test_fraction=0.15):
    """Стратификация по виду на уровне групп, без использования массы."""
    if not (0 < validation_fraction < 1 and 0 < test_fraction < 1 and validation_fraction + test_fraction < 1):
        raise ValueError("Неверные доли разбиения")
    groups, pairs = near_groups(df, tolerance)
    rng = np.random.default_rng(seed)
    manifest = pd.DataFrame({"row_id": df.index, "Species": df.Species.to_numpy(), "group_id": groups.to_numpy()})
    manifest["split"] = ""
    for _, sub in manifest.groupby("Species", sort=True):
        ids = np.sort(sub.group_id.unique())
        if len(ids) < 3:
            raise ValueError("Недостаточно независимых групп для трёх частей")
        rng.shuffle(ids)
        # Фиксированные доли приблизительны: минимум одна группа в val и test.
        n_test = max(1, int(round(len(ids) * test_fraction)))
        n_val = max(1, int(round(len(ids) * validation_fraction)))
        if n_test + n_val >= len(ids):
            raise ValueError("После выделения validation/test не осталось обучающих групп")
        for label, selected in [("test", ids[:n_test]), ("validation", ids[n_test:n_test+n_val]), ("train", ids[n_test+n_val:])]:
            manifest.loc[manifest.group_id.isin(selected), "split"] = label
    assert not (manifest["split"] == "").any()
    assert manifest.groupby("group_id")["split"].nunique().max() == 1
    return manifest, pairs


def outlier_scores(series, multiplier=1.5, mad_threshold=3.5):
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    median = series.median()
    mad = (series - median).abs().median()
    z = 0.6745 * (series - median) / mad if mad > 0 else pd.Series(np.nan, index=series.index)
    return pd.DataFrame({"value": series, "iqr": (series < q1-multiplier*iqr) | (series > q3+multiplier*iqr), "mad": z.abs() > mad_threshold, "robust_z": z}), {
        "q1": float(q1), "q3": float(q3), "iqr": float(iqr), "lower": float(q1-multiplier*iqr), "upper": float(q3+multiplier*iqr), "median": float(median), "mad": float(mad), "mad_status": "ok" if mad > 0 else "undefined_zero_mad"
    }
