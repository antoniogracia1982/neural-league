"""Intercambio entre panel y procesos, seguro frente a bloqueos breves de Windows.

Los ficheros de TELEMETRIA son informativos y nunca deben detener trading PAPER,
investigacion o gestion. Los ficheros de CONTROL conservan errores explicitos si
no se pueden guardar, para no fingir que una orden de parada se ha registrado.
"""
import errno
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from config import DATA, LOGS

STATE = DATA / 'worker.json'
CONTROL = DATA / 'control.json'
LOCK = threading.RLock()
_WARNED = {}
# Demoras acotadas: un bloqueo breve de lectura/antivirus no debe matar el worker.
_RETRIES = 16
_RETRY_DELAY_SECONDS = .06


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError, UnicodeError):
        return {}


def _sharing_violation(exc):
    """Solo reintentar errores recuperables: access denied/share violation/busy."""
    return (isinstance(exc, PermissionError) or
            getattr(exc, 'winerror', None) in (5, 32, 33) or
            getattr(exc, 'errno', None) in (errno.EACCES, errno.EPERM, errno.EBUSY))


def save_json(path, obj):
    """Escritura atomica con archivo temporal UNICO y reintentos ante WinError 5/32.

    Tras un fallo no reemplaza el contenido anterior por un JSON parcial.
    Los errores de I/O permanentes siguen propagandose al llamador.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, ensure_ascii=False, indent=2)
    with LOCK:
        fd, temp_name = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp',
                                         dir=str(path.parent))
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as out:
                out.write(payload)
            for attempt in range(_RETRIES):
                try:
                    os.replace(temp_name, path)
                    return
                except OSError as exc:
                    if attempt == _RETRIES - 1 or not _sharing_violation(exc):
                        raise
                    time.sleep(_RETRY_DELAY_SECONDS)
        finally:
            # Si fallo el replace, no dejar basura ni interferir con reintentos.
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass
            except OSError:
                pass


def save_telemetry(path, obj):
    """La imposibilidad de publicar un heartbeat NO es un fallo de mercado.

    Los eventos reales permanecen en SQLite/JSONL. Para fallos persistentes,
    enviar aviso a worker_console.log con limitacion de frecuencia.
    """
    try:
        save_json(path, obj)
        return True
    except OSError as exc:
        key = str(path)
        now = time.monotonic()
        with LOCK:
            if now - _WARNED.get(key, -1e9) >= 30:
                _WARNED[key] = now
                print(f'WARN TELEMETRIA: no se pudo actualizar {Path(path).name}: '
                      f'{exc}; el motor sigue activo y el historial permanece en SQLite',
                      file=sys.stderr, flush=True)
        return False


def status():
    return read_json(STATE)


def control():
    return read_json(CONTROL)


def command(**kw):
    # No silenciar fallos al escribir una orden de parada o un kill switch.
    with LOCK:
        v = control()
        v.update(kw)
        save_json(CONTROL, v)


def alive(pid):
    if not isinstance(pid, int) or isinstance(pid, bool) or pid < 1:
        return False
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL('kernel32', use_last_error=True)
        k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k.OpenProcess.restype = wintypes.HANDLE
        k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k.WaitForSingleObject.restype = wintypes.DWORD
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        h = k.OpenProcess(0x00100000, False, pid)
        if not h:
            return False
        try:
            return k.WaitForSingleObject(h, 0) == 0x00000102
        finally:
            k.CloseHandle(h)
    try:
        stat = Path(f'/proc/{pid}/stat')
        if stat.exists():
            parts = stat.read_text().split(') ', 1)
            if len(parts) > 1 and parts[1].startswith(('Z', 'X')):
                return False
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except (OSError, ValueError):
        return False
