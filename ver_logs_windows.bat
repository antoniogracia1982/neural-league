@echo off
cd /d "%~dp0"
if "%1"=="" (
  powershell -NoProfile -Command "if(Test-Path 'logs\worker_console.log'){Get-Content 'logs\worker_console.log' -Tail 80 -Wait}else{Write-Host 'Inicia primero el motor'}"
) else (
  powershell -NoProfile -Command "$p='logs\%1_binance.jsonl'; if(!(Test-Path $p)){$p='logs\%1_demo.jsonl'}; if(Test-Path $p){Get-Content $p -Tail 80 -Wait}else{Write-Host 'No hay log para ese proceso'}"
)
