@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv (
  py -3 -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
if not exist data\raw\*.txt (
  echo Добавь свои UTF-8 .txt файлы в папку data\raw и запусти подготовку данных.
  pause
  exit /b 0
)
python scripts\prepare_data.py --input data\raw --vocab-size 2048 --backend auto
python -m nexus_ru.train --config configs\tiny.json
pause
