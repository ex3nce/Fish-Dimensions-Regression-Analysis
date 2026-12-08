"""Проверки данных по схеме и утечек на маленьких фиксированных примерах."""
import copy
import numpy as np
import pandas as pd
from src.data_checks import ROOT, load_json, validate_data_schema, split_groups, near_groups, outlier_scores


def valid_example():
    return pd.DataFrame({"Species": ["Bream"], "Weight": [242.0], "Length1": [23.2], "Length2": [25.4], "Length3": [30.0], "Height": [11.52], "Width": [4.02]})


def test_valid_data_schema():
    assert validate_data_schema(valid_example()) == []


def test_changed_units_detected():
    metadata = copy.deepcopy(load_json("data-metadata.json"))
    metadata["units"]["Length3"] = "mm"
    errors = validate_data_schema(valid_example(), metadata)
    assert any(e["field"] == "Length3" and e["rule"] == "unit" for e in errors)


def test_silent_cm_to_mm_conversion_detected_by_range():
    df = valid_example()
    df["Length3"] *= 10
    errors = validate_data_schema(df)
    assert any(e["field"] == "Length3" and e["rule"] == "range_or_category" for e in errors)


def test_weight_range_detected():
    df = valid_example()
    df["Weight"] = 2500
    assert any(e["field"] == "Weight" for e in validate_data_schema(df))


def test_zero_missing_infinity_and_dtype_detected():
    for value in [0.0, -1.0, np.inf, np.nan]:
        df = valid_example()
        df["Weight"] = value
        assert any(e["field"] == "Weight" for e in validate_data_schema(df))
    df = valid_example()
    df["Length1"] = "23 cm"
    assert any(e["rule"] == "dtype" for e in validate_data_schema(df))


def test_geometry_violation_detected():
    df = valid_example()
    df["Length1"] = 40
    assert any(e["rule"] == "relations" for e in validate_data_schema(df))


def test_split_deterministic_disjoint_and_covers_data():
    df = pd.read_csv(ROOT / "assets/data/Fish.csv")
    df = df.loc[df.Weight > 0]
    first, _ = split_groups(df)
    second, _ = split_groups(df)
    pd.testing.assert_frame_equal(first, second)
    assert set(first.row_id) == set(df.index)
    assert first.groupby("group_id")["split"].nunique().eq(1).all()
    sets = [set(first.loc[first.split.eq(s), "row_id"]) for s in ["train", "validation", "test"]]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert first.loc[first.row_id.isin([142, 143]), "split"].nunique() == 1


def test_groups_do_not_depend_on_target():
    df = pd.read_csv(ROOT / "assets/data/Fish.csv")
    original, _ = near_groups(df)
    df["Weight"] = np.arange(len(df)) * 1000
    changed, _ = near_groups(df)
    pd.testing.assert_series_equal(original, changed)


def test_iqr_mad_and_zero_mad():
    scores, params = outlier_scores(pd.Series([1, 2, 3, 4, 5, 100]))
    assert scores.loc[5, "iqr"] and scores.loc[5, "mad"]
    scores, params = outlier_scores(pd.Series([1, 1, 1, 2]))
    assert params["mad_status"] == "undefined_zero_mad"
    assert scores.robust_z.isna().all()


def test_unknown_species_onehot_does_not_crash():
    from sklearn.preprocessing import OneHotEncoder
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(pd.DataFrame({"Species": ["Bream", "Perch"]}))
    result = encoder.transform(pd.DataFrame({"Species": ["Unknown"]}))
    assert result.shape == (1, 2)
    assert (result == 0).all()
