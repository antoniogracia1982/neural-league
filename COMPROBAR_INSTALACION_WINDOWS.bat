@echo off
setlocal
cd /d "%~dp0"
echo CARPETA: %CD%
echo.
echo [VERSION DEL CODIGO]
findstr /C:"UI_REVISION=" app.py
findstr /C:"const UI_REVISION=" static\dashboard.js
echo.
echo [SERVIDOR 8501]
powershell -NoProfile -Command "try {(Invoke-RestMethod -Uri 'http://127.0.0.1:8501/api/ui-version' -TimeoutSec 2) | ConvertTo-Json -Depth 3} catch {Write-Host 'El puerto 8501 no devuelve identificacion V1.0.0 (apagado o version antigua).'}"
echo.
echo [SERVIDOR 8502]
powershell -NoProfile -Command "try {(Invoke-RestMethod -Uri 'http://127.0.0.1:8502/api/ui-version' -TimeoutSec 2) | ConvertTo-Json -Depth 3} catch {Write-Host 'El puerto 8502 no devuelve identificacion V1.0.0 (apagado o version antigua).'}"
echo.
echo Debe mostrar ui_revision 1.0.0 y campos interval, lab_neural_fraction, lab_symbolic_fraction.
pause
endlocal
