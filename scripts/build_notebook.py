"""Создать собственный учебный блокнот из версионируемого шаблона."""
from pathlib import Path
import nbformat as nbf

root = Path(__file__).resolve().parents[1]
cells = []
def md(text): cells.append(nbf.v4.new_markdown_cell(text))
def code(text): cells.append(nbf.v4.new_code_cell(text))

md("""# Лабораторная №1 — FishGrow: собственный EDA

Владислав Р., группа 22205. Цель: исследовать качество данных, проверить признаки и подготовить честное разбиение для регрессии массы.

Выполнить **Restart Kernel → Run All**. Код не использует массы validation/test для исследования.
Исходный Dash запускается отдельно через `python run.py`; его OLS не является оценкой нашего решения.
Повторно используемая логика находится в src; блокнот по шагам выполняет её и показывает результаты.
""")
code("""from pathlib import Path
import sys, random, json
import numpy as np
import pandas as pd
from IPython.display import display, Markdown, Image

ROOT = Path.cwd()
if not (ROOT / 'src').is_dir():
    ROOT = ROOT.parent
assert (ROOT / 'src').is_dir(), 'Открывайте блокнот внутри папки FishGrow'
sys.path.insert(0, str(ROOT))
random.seed(42)
np.random.seed(42)

from src.data_checks import validate_contract, quality_table, outlier_scores, load_json
from src.eda import prepare_data, passport, analyze_outliers, analyze_hypotheses, make_figures, write_report
print('Python:', sys.version)
print('seed = 42')""")
md("""## 1. Контракт и подготовка

Файл берётся из assets/data/Fish.csv. Схема фиксирует поля, типы, единицы и физические правила.
Нарушения отправляются в карантин до разбиения. Геометрически близкие объекты объединяются по виду и пяти размерам, без использования Weight.
""")
code("""data = prepare_data()
raw = data['raw']
train = data['train']
manifest = data['manifest']
print('SHA256:', data['sha256'])
print('Исходная форма:', raw.shape)
print('Нарушения:', data['violations'])
display(data['quarantine'])
display(quality_table(raw))
assert validate_contract(data['valid']) == []""")
md("""Нулевая масса у row_id=40 не является допустимым измерением живой рыбы. Исходное значение сохранено; вместо выдуманного исправления строка исключается из моделирующих частей. Это фиксированная физическая проверка, а не порог, подстроенный по всему датасету. Пропусков нет; механизм MCAR/MAR/MNAR по этому факту не определяется.

## 2. Паспорт полей

Единицы g/cm подтверждены README закреплённого исходного коммита и подписями приложения. Анатомические точки трёх длин не восстановлены. Верхние границы схемы — контракт этой учебной поставки, а не биологические максимумы.
""")
code("display(passport())\ndisplay(load_json('data-metadata.json'))")
md("""## 3. Групповое разбиение

Похожие строки остаются в одной части. Компоненты связности строятся при отличии каждого размера ≤0.1 см в пределах вида. Далее группы каждого вида перемешиваются с seed=42: около 15% в validation, 15% в test, остальные в train. Из-за малого числа групп доли приблизительны.
""")
code("""display(data['pairs'])
display(pd.crosstab(manifest.Species, manifest.split))
assert manifest.groupby('group_id')['split'].nunique().max() == 1
ids = {s: set(manifest.loc[manifest.split.eq(s), 'row_id']) for s in ['train', 'validation', 'test']}
assert not (ids['train'] & ids['test'] or ids['train'] & ids['validation'] or ids['validation'] & ids['test'])
assert set.union(*ids.values()) == set(data['valid'].index)
print('Train:', len(train), 'Validation:', len(ids['validation']), 'Test:', len(ids['test']))
print('Закрытые значения цели validation/test не отображаются.')""")
md("""Рыба предполагается единицей наблюдения, но реальных ID рыбы/фермы/партии нет. Группировка размеров лишь уменьшает риск зависимости. Получение групповых метаданных потребует нового разбиения.

## 4. Описательная статистика train
""")
code("""display(train.head())
display(train.describe().T)
display(train.Species.value_counts().rename('n_train'))
print('Поля с уникальностью >90% (это только кандидаты, не доказательство ID):')
display((train.nunique() / len(train)).loc[lambda x: x > 0.9])""")
md("""## 5. IQR и MAD

IQR = Q3 − Q1. Подозрительными считаются значения за пределами [Q1 − 1.5 IQR; Q3 + 1.5 IQR].
MAD = median(|x − median(x)|). Устойчивый z = 0.6745 (x − median(x)) / MAD; правило |z|>3.5.
Коэффициенты являются эвристикой. Если MAD=0, оценка z неопределённа; автоматическое удаление недопустимо.
""")
code("""# Прямое вычисление для понимания формул на массе TRAIN.
x = train['Weight']
q1, q3 = x.quantile([0.25, 0.75])
iqr = q3 - q1
lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
median = x.median()
mad = (x - median).abs().median()
z = 0.6745 * (x - median) / mad if mad > 0 else pd.Series(np.nan, index=x.index)
print('IQR:', iqr, 'границы:', lower, upper, 'MAD:', mad)
print('IQR-масса:', x.index[(x < lower) | (x > upper)].tolist())
print('MAD-масса:', x.index[z.abs() > 3.5].tolist())

candidates, thresholds, species_outliers = analyze_outliers(train)
display(thresholds)
display(candidates)
display(species_outliers)""")
md("""Статистически крайние рыбы сохранены: положительные согласованные размеры не дают основания считать их ошибкой. В таблице кандидатов каждая пара строка-признак имеет решение. Дополнительная проверка внутри вида показывает, что глобальный и групповой контексты могут давать разные флаги.

## 6. Две гипотезы о признаках

H1: приближённый объём Length3×Height×Width сильнее линейно связан с массой, чем Length3.
H2: медиана относительной высоты Height/Length3 у Bream выше, чем у Perch.

Проверка исследовательская: корреляция и групповой bootstrap; точность модели на тесте не заявляется.
""")
code("""# Только измерения, без целевой переменной в новых входных признаках.
approx_volume = train['Length3'] * train['Height'] * train['Width']
relative_height = train['Height'] / train['Length3']
assert np.allclose(approx_volume, train['ApproxVolume'])
assert np.allclose(relative_height, train['HeightLengthRatio'])
hypotheses = analyze_hypotheses(train, manifest)
display(hypotheses['correlations'])
display(hypotheses['per_species'])
print('H1: delta Pearson =', hypotheses['delta'], '95% group-bootstrap CI =', hypotheses['delta_ci'])
print('H2: delta median =', hypotheses['ratio_difference'], '95% group-bootstrap CI =', hypotheses['ratio_ci'])""")
md("""Bootstrap повторно выбирает группы с возвращением 1000 раз. В каждом повторе пересчитывается разность. Квантили 2.5% и 97.5% дают исследовательский интервал. Пограничный интервал H1 не означает гарантированного улучшения будущей модели. Число независимых наблюдений и состав видов ограничивают выводы.

## 7. Визуализации

Сохраняем 8 фигур: обычная/логарифмическая масса, виды, pairplot, корреляции, качество, выбросы, объём и относительная высота. Все исследовательские фигуры используют train.
""")
code("""figures = make_figures(data, candidates)
summary, captions = write_report(data, candidates, thresholds, species_outliers, hypotheses, figures)
print('Созданы Markdown и автономный HTML, тестовая цель не исследовалась.')""")
for name in ["01-weight-distribution.png", "02-species.png", "03-pairplot.png", "04-correlations.png", "05-quality.png", "06-outliers.png", "07-volume-hypothesis.png", "08-proportions.png"]:
    code(f"display(Image(filename=str(ROOT / 'reports/figures/{name}')))\ndisplay(Markdown(captions['{name}']))")
md("""## 8. Кодирование вида и мультиколлинеарность

One-hot представляет каждый вид отдельным индикатором. Кодировщик обучается только на train.
handle_unknown='ignore' позволяет технически обработать новый вид, но не доказывает качество прогноза для него.
Сильно коррелирующие длины могут сделать коэффициенты OLS нестабильными. Признаки не удаляются автоматически; в будущей работе сравнить сокращённый набор и регуляризацию на validation.
""")
code("""from sklearn.preprocessing import OneHotEncoder
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
encoded_train = encoder.fit_transform(train[['Species']])
print('Train shape:', encoded_train.shape)
print('Новый вид:', encoder.transform(pd.DataFrame({'Species': ['Unknown']})))
print('Корреляция Length1–Length2:', train.Length1.corr(train.Length2))""")
md("""## 9. Утечки и ограничения

1. Статистики всей таблицы: imputer/scaler/пороги обучать только на train.
2. Повторы: одинаковые и близкие измерения держать в одной части.
3. Идентификаторы: row_id и group_id служат трассировке и не входят в X.
4. Постфактум-поля: проверить доступность измерения в момент предсказания.
5. Подбор по тесту: test закрыт до финальной оценки.
6. Масса в признаке: не использовать Weight при вычислении X.
7. Скрытые партии: истинные зависимости неизвестны без метаданных.
8. Исходная OLS: in-sample R² не является независимой оценкой.

Малый набор и рыночный отбор ограничивают перенос на новые фермы и дикую популяцию.
""")
md("""## 10. Дополнительная часть и итог

Автоматический reports/lab01-report.html содержит результаты и встроенные графики, работает без Интернета.
Формальная схема configs/data-schema.json проверяется вместе с метаданными единиц.
tests/test_data_checks.py проверяет изменение cm→mm, скрытое умножение длины на 10 и выход массы за пределы.
CSV не хранит единиц; смену масштаба внутри допустимых диапазонов гарантированно обнаружить невозможно.

Использовался Codex: генерация и объяснение кода, тестов и документации; результат проверен исполнением,
контрактами, просмотром графиков и исходного приложения. Подробный журнал в reports/ai-usage.md.
Удалённый Pull Request и независимое рецензирование остаются отдельным требованием сдачи.
""")
code("""display(summary)
assert summary['test_opened'] is False
assert len(figures) >= 7
assert (ROOT / 'reports/lab01-report.html').exists()
print('EDA завершён. Следующий эксперимент — честная регрессия с оценкой на validation.')""")

notebook = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python", "version": "3.12"}})
nbf.validate(notebook)
(root / "notebooks").mkdir(exist_ok=True)
nbf.write(notebook, root / "notebooks/01-eda.ipynb")
print(f"Created notebook: {len(cells)} cells")
