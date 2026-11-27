@echo off
setlocal
cd /d "%~dp0"
if not defined OPENBLAS_NUM_THREADS set "OPENBLAS_NUM_THREADS=1"
if not defined OMP_NUM_THREADS set "OMP_NUM_THREADS=1"
if not defined MKL_NUM_THREADS set "MKL_NUM_THREADS=1"
if not defined BTC_PORT set "BTC_PORT=8501"
title NEURAL LEAGUE V1.0.0 - PORT %BTC_PORT%
if not exist ".venv\Scripts\python.exe" (
  echo Creando entorno Python 3.11+...
  py -3 -m venv .venv
  if errorlevel 1 (echo ERROR: instala Python 3.11 o superior & pause & exit /b 1)
)
if not exist ".venv\installed_v5.flag" (
  echo Instalando dependencias...
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (echo ERROR de instalacion & pause & exit /b 1)
  echo OK > ".venv\installed_v5.flag"
)
echo.
echo ============================================
echo NEURAL LEAGUE V1.0.0 - PAPER
ECHO Puerto: %BTC_PORT%
ECHO Carpeta: %CD%
ECHO ============================================
".venv\Scripts\python.exe" inicio_verificado.py
if errorlevel 1 (echo Verifica el mensaje anterior. & pause)
endlocal
