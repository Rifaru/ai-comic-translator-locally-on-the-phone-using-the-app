@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo [DEBUG] Проверка версии Python...
python --version
if errorlevel 1 (
    echo [ERROR] Python не найден!
    pause
    exit
)

if not exist venv (
    echo [DEBUG] Создание окружения...
    python -m venv venv
)

call venv\Scripts\activate

echo [DEBUG] Установка зависимостей...
pip install -r requirements.txt

echo [DEBUG] Запуск приложения...
python main.py

if errorlevel 1 (
    echo [ERROR] Приложение упало с ошибкой.
    pause
)
pause