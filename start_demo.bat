@echo off
cd /d "%~dp0"
title RAG source attribution demo
call .venv\Scripts\activate.bat
start "" cmd /c "timeout /t 25 /nobreak >nul & start http://localhost:8000"
echo Starting the demo on http://localhost:8000  (close this window to stop it)
uvicorn app.server:app --port 8000
pause
