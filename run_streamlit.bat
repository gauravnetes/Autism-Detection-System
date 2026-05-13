@echo off
cd /d "%~dp0"
REM Use project venv if present (avoids 'streamlit' not on PATH)
if exist "%~dp0.venv\Scripts\python.exe" (
  "%~dp0.venv\Scripts\python.exe" -m streamlit run app.py
) else (
  python -m streamlit run app.py
)
