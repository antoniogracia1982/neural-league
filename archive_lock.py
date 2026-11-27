"""Mutex de archivos multi-proceso (Windows/Linux) para archivo + backup conjunto."""
import os
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def archive_lock(path,timeout=90):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # Nunca borrar el fichero de lock mientras haya procesos en ejecución:
    # se bloquea el byte inicial, no la existencia del archivo.
    with path.open('a+b') as f:
        if f.tell()==0:
            f.write(b'0');f.flush()
        f.seek(0)
        deadline=time.monotonic()+timeout
        locked=False
        while not locked:
            try:
                if os.name=='nt':
                    import msvcrt
                    msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
                else:
                    import fcntl
                    fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                locked=True
            except (OSError,IOError):
                if time.monotonic()>deadline:
                    raise TimeoutError('Archivo histórico ocupado durante demasiado tiempo')
                time.sleep(.1)
        try:
            yield
        finally:
            if os.name=='nt':
                f.seek(0)
                msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(f.fileno(),fcntl.LOCK_UN)
