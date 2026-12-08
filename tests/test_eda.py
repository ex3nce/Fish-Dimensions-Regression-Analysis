"""Проверки фактической поставки и воспроизводимых исследовательских результатов."""
import numpy as np
from src.eda import CONFIG, prepare_data, analyze_outliers, analyze_hypotheses


def test_real_data_quarantine_and_split():
    data = prepare_data()
    assert data['raw'].shape == (159, 7)
    assert data['quarantine'].index.tolist() == [40]
    assert len(data['train']) == 111
    assert data['manifest'].split.value_counts().to_dict() == {'train': 111, 'validation': 24, 'test': 23}
    assert data['sha256'] == '8dada2c9e9af1034667670120f6782fa9500320cc85461095554ac7e3aabbe0e'


def test_feature_construction_and_anomaly_methods():
    data = prepare_data()
    train = data['train']
    assert np.allclose(train.ApproxVolume, train.Length3 * train.Height * train.Width)
    candidates, thresholds, _ = analyze_outliers(train)
    mass = candidates.loc[candidates.field.eq('Weight')]
    assert mass.row_id.tolist() == [144]
    assert mass.iqr.all() and mass.mad.all()
    assert set(candidates.loc[candidates.field.eq('Length1'), 'row_id']) == {141, 144}


def test_test_targets_do_not_affect_hypotheses(monkeypatch):
    # Здесь проверяем отсутствие зависимости от test, а не точность bootstrap-интервала.
    monkeypatch.setitem(CONFIG, 'bootstrap_repeats', 20)
    data = prepare_data()
    first = analyze_hypotheses(data['train'], data['manifest'])
    # Синтетическая мутация в памяти: реальный CSV не меняется и реальные цели test не выводятся.
    test_ids = data['manifest'].loc[data['manifest'].split.eq('test'), 'row_id']
    data['valid'].loc[test_ids, 'Weight'] = -999
    second = analyze_hypotheses(data['train'], data['manifest'])
    assert first['delta'] == second['delta']
    assert first['delta_ci'] == second['delta_ci']
    assert first['ratio_ci'] == second['ratio_ci']
