"""Evita que el acceso directo de V1.0.0 abra por error otra instalación.

Retorna 0 cuando el puerto está libre; 2 si hay servidor activo de la misma
carpeta y 3 si el puerto corresponde a otra instalación/versión.
No detiene procesos y no toca bases de datos.
"""
import hashlib
import json
from pathlib import Path
import socket
import sys
from urllib.request import urlopen

HOST = '127.0.0.1'
PORT = int(__import__('os').environ.get('BTC_PORT', '8501'))
REVISION = '1.0.0'
THIS_INSTALL_ID = hashlib.sha256(str(Path(__file__).resolve().parent).encode('utf8')).hexdigest()[:12]


def inspect_server():
    try:
        with socket.create_connection((HOST, PORT), timeout=0.5):
            pass
    except OSError:
        return 0
    try:
        with urlopen(f'http://{HOST}:{PORT}/api/ui-version', timeout=2) as response:
            server = json.loads(response.read(8192).decode('utf8'))
    except Exception:
        print('ERROR: puerto 8501 ocupado por un servidor que no reconoce V1.0.0.')
        print('Cierra la ventana del programa anterior y vuelve a iniciar.')
        return 3
    match = (server.get('ui_revision') == REVISION and
             server.get('installation_id') == THIS_INSTALL_ID)
    if match:
        print('Ya existe un servidor de ESTA instalación en http://127.0.0.1:8501')
        print('No inicies una segunda instancia. Usa el navegador existente.')
        return 2
    print('ERROR: el puerto 8501 está ocupado por OTRA instalación de Neural League.')
    print('Versión servida:', server.get('ui_revision', server.get('version', 'desconocida')))
    print('Instalación servida:', server.get('installation_id', 'sin identificador'))
    print('Instalación de esta carpeta:', THIS_INSTALL_ID)
    print('Cierra la ventana de la otra instancia; NO borres los datos.')
    return 3


if __name__ == '__main__':
    sys.exit(inspect_server())
