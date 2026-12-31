# Start CineMatch FastAPI backend and Streamlit frontend in separate windows.
$root = Split-Path -Parent $PSScriptRoot
Write-Host "Starting CineMatch Backend (http://127.0.0.1:8000)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root'; uvicorn backend.main:app --reload --port 8000"
Start-Sleep -Seconds 3
Write-Host "Starting CineMatch Frontend (http://localhost:8501)..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root'; streamlit run frontend/app.py"
