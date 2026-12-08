# Исходное состояние и совместимость

Источник: https://github.com/tylerrussin/Fish-Dimensions-Regression-Analysis
Коммит: `1f65547b63c3043e2dcfff0c6435afa993331d4e`.
Проверены run.py, app.py, pages/, assets/, Pipfile и Pipfile.lock.

Исходный Pipfile требует Python 3.7. На компьютере доступен Python 3.12.14 (Windows x64).
В чистом .venv до установки зависимостей `python run.py` завершился:
`ModuleNotFoundError: No module named 'dash'`.
Команда создания .venv потребовала повторить ensurepip вне ограниченной среды выполнения;
это ограничение среды помощника, а не дефект исходного приложения.

Проверка старого бинарного пакета из lock:
`python -m pip install --dry-run --only-binary=:all: numpy==1.21.5`
завершилась `No matching distribution found for numpy==1.21.5` на Python 3.12.
Lock также фиксирует pandas 1.3.5, scipy 1.7.3, statsmodels 0.13.2 и Dash 2.1.0.
Полная установка Python 3.7 и исходного lock не выполнялась; точное исходное окружение
не воспроизведено. Это явно документированное ограничение.

Принято решение сохранить Pipfile/Pipfile.lock без изменений и использовать отдельный
requirements-course.txt с версиями для Python 3.12. Подбирается Dash 2.x для сохранения
app.run_server. Исходная модель и её данные не используются для проверки качества нового EDA:
pages/predictions.py обучает OLS на всём CSV при импорте. Авторский R² из README —
in-sample результат, а не независимая тестовая оценка.

Дальнейшие результаты запуска и проверки страниц приведены в baseline-result.json.
