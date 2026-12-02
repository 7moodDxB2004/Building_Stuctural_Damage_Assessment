@echo off
REM Starts the Building Condition Dashboard and opens it in the browser.
cd /d "%~dp0.."
if exist ".venv\Scripts\activate.bat" call ".venv\Scripts\activate.bat"
python -c "import flask" 2>nul || (
  echo Installing Flask...
  pip install flask
)
start "" http://127.0.0.1:5000
python dashboard\app.py
pause
