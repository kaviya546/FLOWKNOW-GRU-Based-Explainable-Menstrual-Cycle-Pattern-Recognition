
@echo off
title FlowKnow Backend

cd /d "%~dp0\backend"

:START
echo Starting FlowKnow backend...

"..\.venv311\Scripts\python.exe" -m uvicorn main:app --host 127.0.0.1 --port 8000

echo Backend stopped. Restarting in 5 seconds...
timeout /t 5 /nobreak
goto START
