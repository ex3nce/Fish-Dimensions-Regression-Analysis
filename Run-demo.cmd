@echo off
cd /d "%~dp0"
echo FishGrow Lab 01
echo 1 - Open HTML report
echo 2 - Open Jupyter notebook
echo 3 - Run original Dash application
echo 4 - Run tests
echo 5 - Rebuild analysis and HTML
echo 6 - Execute notebook in a fresh kernel
set /p action=Choose 1-6:
if "%action%"=="1" start "" "%~dp0reports\lab01-report.html"
if "%action%"=="2" ".venv\Scripts\python.exe" -m notebook notebooks/01-eda.ipynb --ip=127.0.0.1
if "%action%"=="3" ".venv\Scripts\python.exe" run.py
if "%action%"=="4" ".venv\Scripts\python.exe" -m pytest -q
if "%action%"=="5" ".venv\Scripts\python.exe" -m src.eda
if "%action%"=="6" ".venv\Scripts\python.exe" scripts/execute_notebook.py
pause
