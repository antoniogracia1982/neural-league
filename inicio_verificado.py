"""Inicio verificable V1.0.0: nunca abre un dashboard de otra instalación.

No toca bases de datos ni detiene instancias ajenas. Puede arrancar por BTC_PORT=8502.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parent
REV = '1.0.0'
INSTALL_ID = hashlib.sha256(str(ROOT.resolve()).encode('utf8')).hexdigest()[:12]
HOST = '127.0.0.1'


def port_busy(port: int) -> bool:
    try:
        with socket.create_connection((HOST, port), timeout=0.4):
            return True
    except OSError:
        return False


def current_server(port: int):
    try:
        with urlopen(f'http://{HOST}:{port}/api/ui-version', timeout=1) as response:
            return json.loads(response.read(8192).decode('utf-8'))
    except Exception:
        return None


def is_this_install(data: dict | None) -> bool:
    return bool(data and data.get('ui_revision') == REV and
                data.get('installation_id') == INSTALL_ID)


def main() -> int:
    port = int(os.environ.get('BTC_PORT', '8501'))
    if not 1 <= port <= 65535:
        print('ERROR: BTC_PORT fuera de rango')
        return 2
    base = f'http://{HOST}:{port}'
    browser_url = f'{base}/?instalacion={INSTALL_ID}&revision={REV}'
    print(f'CARPETA DE CODIGO: {ROOT}')
    print(f'REVISION ESPERADA: {REV} | INSTALACION: {INSTALL_ID}')
    print(f'PUERTO: {port}\n')

    if port_busy(port):
        data = current_server(port)
        if is_this_install(data):
            print('Ya existe un servidor de esta carpeta y revision. Abriendo su panel.')
            webbrowser.open(browser_url)
            return 0
        print('ERROR: el puerto está ocupado por OTRA versión/instalación.')
        if data:
            print('Servidor detectado:', json.dumps(data, ensure_ascii=False)[:600])
        else:
            print('El servidor no devuelve /api/ui-version (posible instalación antigua).')
        print('No se abrirá el navegador equivocado.')
        if port == 8501:
            print('Ejecuta iniciar_windows_8502.bat (dentro de esta misma carpeta)')
            print('o cierra la otra instalación y ejecuta iniciar_windows.bat.')
        else:
            print('Detén el programa que ocupa este puerto antes de volver a iniciar.')
        return 3

    print('Iniciando servidor de la carpeta indicada...')
    env = os.environ.copy()
    env['BTC_PORT'] = str(port)
    proc = subprocess.Popen([sys.executable, '-u', str(ROOT / 'app.py')], cwd=ROOT, env=env)
    try:
        for _ in range(150):  # Comprobar la identidad; NO abrir solo porque el puerto responde.
            if proc.poll() is not None:
                print('ERROR: el servidor terminó durante el inicio. Consulta la consola y logs.')
                return 4
            data = current_server(port)
            if is_this_install(data):
                print(f'OK: SERVIDOR VERIFICADO {REV} · {base}')
                print('Campos disponibles: Temporalidad, PPO neuronal e Indicador inventado.')
                webbrowser.open(browser_url)
                break
            if data is not None:
                print('ERROR: otro servidor respondió en el puerto durante el arranque.')
                proc.terminate()
                return 5
            time.sleep(0.2)
        else:
            print('ERROR: el servidor no llegó a confirmar su identidad.')
            proc.terminate()
            return 6
        return proc.wait()
    except KeyboardInterrupt:
        print('\nCerrando servidor iniciado por esta ventana...')
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=7)
            except subprocess.TimeoutExpired:
                proc.kill()
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
