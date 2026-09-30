# FishGrow — лабораторная №1 (EDA + дополнительная часть)

Владислав Р., группа 22205. Ветка `lab/01-eda`.
Исходный коммит: `1f65547b63c3043e2dcfff0c6435afa993331d4e`.

Начать просмотр: **reports/lab01-report.html** (двойной щелчок, работает без сети).
Подготовка к защите: **reports/defense-guide.html** или **reports/defense-guide.md**. Блокнот: **notebooks/01-eda.ipynb**.
Главные команды выполняются из корня FishGrow, а не из родительской папки с PDF.

## Быстрый запуск на этом компьютере

Окружение `.venv` уже установлено. Активация не требуется:

```powershell
cd "D:\Владик\Учеба\Введение в ИИ\FishGrow"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.eda
.\.venv\Scripts\python.exe scripts/execute_notebook.py
```

Первая команда проверяет контракты и отсутствие утечки. Вторая пересоздаёт графики,
таблицы, Markdown и автономный HTML. Третья выполняет все ячейки в новом ядре и сохраняет
блокнот с результатами. На первом запуске возможна задержка из-за импорта библиотек и шрифтов.

Исходное приложение:

```powershell
.\.venv\Scripts\python.exe run.py
```

Открыть `http://127.0.0.1:8050/`, затем Predictions. Остановить сервер: Ctrl+C.
Запускается run.py, app.py отдельно не нужен.

Jupyter для просмотра и ручного Restart Kernel → Run All:

```powershell
.\.venv\Scripts\python.exe -m notebook notebooks/01-eda.ipynb --ip=127.0.0.1
```

Выбрать Python 3. Если отображается не то окружение, установить локальный kernelspec:

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name python3 --display-name "FishGrow Python 3.12"
```

Командный запуск `scripts/execute_notebook.py` всегда использует текущий Python из .venv.
Также есть `Run-demo.cmd` с выбором действия и `Show-report.cmd` для HTML.

## Чистое окружение

Проверено на Windows x64, Python 3.12.14. При наличии Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-course-lock.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/execute_notebook.py
```

Точные версии всех установленных пакетов сохранены в requirements-course-lock.txt;
прямые зависимости — requirements-course.txt. pip freeze фиксирует версии, но не хеши пакетов.
Старые Pipfile/Pipfile.lock сохранены: они требуют Python 3.7. Точное исходное окружение
не воспроизведено; ограничения и ошибка старой numpy описаны в reports/baseline.md.
Python-код исходного приложения для запуска менять не потребовалось.

## Результаты и структура

- reports/lab01-report.md — полный отчёт и паспорт данных;
- reports/lab01-report.html — автоматически созданный HTML со встроенными графиками;
- reports/figures/ — восемь фигур с единицами и подписями;
- reports/tables/ — качество, разбиение, пороги, аномалии и гипотезы;
- configs/data-schema.json — формальный контракт типов, единиц, диапазонов и отношений;
- configs/data-metadata.json — сведения об единицах из источника;
- configs/experiment.json — seed, пороги и параметры анализа;
- src/data_checks.py — повторно используемые проверки и группировка;
- src/eda.py — вычисления и автоматическая сборка отчёта;
- tests/test_data_checks.py — быстрые проверки, включая изменение единиц и диапазонов;
- reports/baseline-result.json — фактическая проверка исходного приложения;
- reports/notebook-verification.json — исполнение в новом ядре;
- reports/decisions.md — журнал решений;
- reports/ai-usage.md — документирование применения Codex;
- reports/pull-request-draft.md — черновик описания запроса на слияние;
- reports/defense-guide.md — объяснения кода, результатов и контрольных вопросов.

159 исходных строк; row_id=40 с Weight=0 помещён в карантин. Осталось 158 строк:
111 train, 24 validation, 23 test. Близкие геометрии объединены без использования массы.
Все исследовательские графики, IQR/MAD и гипотезы используют только train.
Test не открыт. Собственная регрессионная модель не обучалась — это лабораторная EDA.

Источник CSV: assets/data/Fish.csv, SHA256
`8dada2c9e9af1034667670120f6782fa9500320cc85461095554ac7e3aabbe0e`.
Смысл полей и ограничения лицензии — data/README.md. Исходный CSV не изменён.

## Сдача и Git

Локальная ветка создана и содержит настоящие коммиты по этапам. Для просмотра:

```powershell
git branch --show-current
git log --oneline master..lab/01-eda
```

Личный удалённый репозиторий, Pull Request и независимое рецензирование пока отсутствуют.
Очная демонстрация не означает автоматического выполнения этих требований инструкции.
Чтобы оформить PR, создать пустой личный репозиторий и использовать его как origin,
сохранив исходный адрес в upstream. Не отправлять лабораторную в чужой исходный origin.
Инструкция и подготовленный текст — reports/pull-request-draft.md.

## Использование ИИ

Codex подготовил новый анализ, тесты и документы по явному запросу автора. Код проверен
выполнением, тестами, браузером и просмотром графиков. Принятые/отклонённые предложения
и ограничения изложены в reports/ai-usage.md. Автор должен разобрать решение перед защитой.

---

# Исходное описание проекта (сохранено)

# Fish Dimensions Regression Analysis

### Introduction

The Fish Dimension Regression Analysis repo aims to perform statistical analysis on the given fish market dataset. The analysis involves hypothesis testing and performing a multi-dimensional linear regression on the dataset.

### Usage

**Interactive Web Application**

A Dash web application has been created on Heroku servers to demonstrate the linear regression (Ordinary Least Squared) predictive model. The interactive model takes user inputs on a given fish’s vertical length, diagonal length, horizontal length, height, width and predicts a target fish weight.


**Please allow roughly 30 seconds for the server to boot up when clicking the link below**

The interactive web application can be found [Here](https://fish-market-dataset-analysis.herokuapp.com/)

# Overview of Statistical Analysis on Dataset

**The Dataset**

The dataset includes seven features containing categorical and numerical data on fish species, weight, and five length measurements. The dataset was created by Aung Pyae and is hosted on the website [kaggle.com](https://www.kaggle.com/aungpyaeap/fish-market). The dataset is optimal for regression modeling as there is a strong correlation between fish length and fish weight. During linear regression analysis, the “Weight” feature is used as the target feature.

**Features**

-	Species (str): The type of fish
-	Weight (int): The recorded Weight of the fish in grams (g)
-	Length1 (int): Vertical length in centimeters (cm)
-	Length2 (int): Diagonal length in centimeters (cm)
-	Length3 (int): Cross length in centimeters (cm)
-	Height (int): Height in centimeters (cm)
-	Width (int): Diagonal width in centimeters (cm)

 **Weight Distribution**

 ![Weight Distribution](assets/img/weight_distribution.png "Weight Distribution")

**Central Limit Theorem and Effect on Weight Distribution**

![CLT](assets/img/clt.png "CLT")

**Dimensionality Reduction**

Using the features “Length3”, ”Height”, and “Width” a feature “Volume” can be created that has a strong correlation to fish weight. Additionally, a higher R2 score is achieved with the addition of the “Volume” feature as it explains more variation around the mean when compared to the other features individually.

![linear1](assets/img/linear1.png "linear1")

![linear2](assets/img/linear2.png "linear2")

**Hypothesis Testing**

**Null Hypothesis:**

-	The coefficient of our compared features to target will be equal to zero

**Alternative Hypothesis:**

-	The coefficient of our compared features to target will not be equal to zero

**Graphed Linear Regression and 95% Confidence Intervale**

![ci](assets/img/ci.png "ci")

**Inference for Linear Regression**

It is found that the R2 and Adj. R2 values (the percentage of variation that can be explained by the feature) rank at 0.961 and 0.960 which is a notable improvement from the 0.88 Adj. R2 value before the volume dimensionality reduction feature. Overall, we reject the Null Hypothesis since the p-values are equal to zero and are below the set p-value threshold of 0.05.

```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:                 Weight   R-squared:                       0.961
Model:                            OLS   Adj. R-squared:                  0.960
Method:                 Least Squares   F-statistic:                     629.7
Date:                Tue, 07 Dec 2021   Prob (F-statistic):          1.22e-104
Time:                        17:27:19   Log-Likelihood:                -901.52
No. Observations:                 159   AIC:                             1817.
Df Residuals:                     152   BIC:                             1839.
Df Model:                           6                                        
Covariance Type:            nonrobust                                        
==============================================================================
                coef    std err          t      P>|t|      [0.025      0.975]
------------------------------------------------------------------------------
Intercept   -102.8532     28.695     -3.584      0.000    -159.547     -46.160
Volume         0.2009      0.012     17.288      0.000       0.178       0.224
Length1       20.9835     23.545      0.891      0.374     -25.534      67.501
Length2        8.5528     24.342      0.351      0.726     -39.539      56.645
Length3      -13.9921     10.146     -1.379      0.170     -34.038       6.054
Height       -17.1465      5.724     -2.995      0.003     -28.456      -5.837
Width        -10.0436     12.015     -0.836      0.405     -33.782      13.695
==============================================================================
Omnibus:                       59.346   Durbin-Watson:                   0.951
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              412.609
Skew:                           1.131   Prob(JB):                     2.53e-90
Kurtosis:                      10.561   Cond. No.                     1.33e+04
==============================================================================
```
**Hypothesis Testing Market Fish Versus Wild Fish**

Hypothesis testing to see if the sample data collected on fish available in markets has a statistically significant difference from the population of fish in the wild.

**Initial Hypothesis**

**Null Hypothesis:**

-	The species market sample weight will be related to the species population as a whole weight

**Alternative Hypothesis:**

-	The species market sample weight will **not** be related to the species population sample weight

Setting a p-value threshold of 5%, 0.05

Using only Perch and Bream fish since their samples are each over 30

**T-Test on Species Weights Results**

In the case of the Bream Fish sample weight versus the Bream Fish population weight:

-	t-score: ~ -25.22
-	p-value: ~ 1.34e-23

The p-value is less than 0.05. We reject the null hypothesis showing there is a statistically significant difference between the mean weights

In the case of the Perch Fish sample weight versus the Perch Fish population weight:

-	t-score: ~ -14.48
-	p-value: ~ 0.00049

The p-value is less than 0.05. We reject the null hypothesis showing there is a statistically significant difference between the mean weights

In the case of the Perch Fish sample weight versus the Bream Fish sample weight:

-	t-score: ~ -3.61
-	p-value: ~ 0.00049

The p-value was less than 0.05. We reject the null hypothesis showing there is a statistically significant difference between the mean weights

**Hypothesis Testing Market Fish Versus Wild Fish Conclusion**

The fish captured for use in markets is statistically different from the fish found in the wild. The consequence of this is that the work done following this hypothesis testing such as (Linear Regression and Prediction Pipeline) will not have a use case in the population of fish as a whole but only for fish found in fish markets similar to where Aung Pyae's fish market data was collected.
