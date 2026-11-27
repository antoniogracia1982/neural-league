@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m unittest discover -s tests -p "test_v563_optimization.py" -v
) else (
  py -3 -m unittest discover -s tests -p "test_v563_optimization.py" -v
)
pause
