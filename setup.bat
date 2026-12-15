@echo off
rem Разовая установка окружения (можно удалить после настройки)
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Создаю виртуальное окружение...
    python -m venv .venv
    if errorlevel 1 (
        echo Не найден Python. Установите Python 3.10+ и повторите.
        pause
        exit /b 1
    )
)

echo Устанавливаю зависимости...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Ошибка установки зависимостей.
    pause
    exit /b 1
)

echo.
".venv\Scripts\python.exe" download_models.py
if errorlevel 1 (
    echo Не удалось подготовить модели OpenCV. Проверьте сообщение выше.
    pause
    exit /b 1
)
echo Готово. Запускайте "GuardianGUI.pyw" без консоли.
pause
