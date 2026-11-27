@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Instala el proyecto primero con iniciar_windows.bat
 pause
 exit /b 1
)
echo.
echo IMPORTANTE: DETENER MOTOR Y CERRAR DASHBOARD ANTES DE CONTINUAR.
echo El programa crea un BACKUP completo de las dos SQLite antes de migrar.
echo.
choice /M "Has detenido TODOS los procesos de Neural League"
if errorlevel 2 exit /b 1
".venv\Scripts\python.exe" mantenimiento_archivo.py --mode binance --batch 256 --vacuum
if errorlevel 1 (
 echo ERROR: revisa la consola, no borres ningun archivo.
) else (
 echo MANTENIMIENTO TERMINADO. Revisa data\backups\.
)
pause
