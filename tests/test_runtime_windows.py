"""Regresiones para WinError 5/32: bloqueos lectores NO derriban el motor."""
import errno
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import runtime


class RuntimeWindowsRegressionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'research_binance.json'
        runtime.save_json(self.path, {'stage': 'INICIAL'})

    def test_retry_windows_access_denied_then_commit(self):
        real_replace = runtime.os.replace
        called = [0]
        def flaky_replace(src, dst):
            called[0] += 1
            if called[0] <= 3:
                raise PermissionError(errno.EACCES, 'Windows bloquea el destino')
            return real_replace(src, dst)
        with patch.object(runtime.os, 'replace', side_effect=flaky_replace), \
             patch.object(runtime.time, 'sleep', return_value=None):
            runtime.save_json(self.path, {'stage': 'ESPERANDO', 'percent': 100})
        self.assertEqual(called[0], 4)
        self.assertEqual(json.loads(self.path.read_text())['percent'], 100)
        self.assertEqual(list(self.path.parent.glob('*.tmp')), [])

    def test_persistent_windows_denial_does_not_crash_telemetry(self):
        with patch.object(runtime.os, 'replace',
                          side_effect=PermissionError(errno.EACCES, 'Windows bloqueo')), \
             patch.object(runtime.time, 'sleep', return_value=None):
            ok = runtime.save_telemetry(self.path, {'stage':'ESPERANDO'})
        self.assertFalse(ok)
        self.assertEqual(runtime.read_json(self.path), {'stage':'INICIAL'})
        self.assertEqual(list(self.path.parent.glob('*.tmp')), [])

    def test_control_writes_not_silenced(self):
        with patch.object(runtime.os, 'replace',
                          side_effect=PermissionError(errno.EACCES, 'Windows bloqueo')), \
             patch.object(runtime.time, 'sleep', return_value=None):
            with self.assertRaises(PermissionError):
                runtime.save_json(self.path, {'stop':True})
        self.assertEqual(runtime.read_json(self.path), {'stage':'INICIAL'})

    def test_nonretryable_disk_error_does_not_loop(self):
        called=[0]
        def nonretryable(src,dst):
            called[0]+=1
            raise OSError(errno.ENOSPC, 'Sin espacio')
        with patch.object(runtime.os, 'replace',side_effect=nonretryable), \
             patch.object(runtime.time, 'sleep') as sleeper:
            with self.assertRaises(OSError):
                runtime.save_json(self.path, {'stage':'CAMBIO'})
            sleeper.assert_not_called()
        self.assertEqual(called[0],1)

    def test_reader_and_writer_never_see_partial_json(self):
        errors=[]
        def writer():
            try:
                for i in range(80):
                    runtime.save_json(self.path, {'seq':i,'payload':'datos'*100})
            except Exception as e:
                errors.append(e)
        def reader():
            try:
                for _ in range(400):
                    result=runtime.read_json(self.path)
                    if result and 'seq' not in result and result.get('stage')!='INICIAL':
                        errors.append(ValueError('JSON corrupto'))
            except Exception as e:
                errors.append(e)
        threads=[threading.Thread(target=writer)] + [threading.Thread(target=reader) for _ in range(3)]
        for t in threads:t.start()
        for t in threads:t.join()
        self.assertEqual(errors,[])
        self.assertEqual(runtime.read_json(self.path)['seq'],79)

    def test_process_state_uses_best_effort_telemetry(self):
        import processes
        from types import SimpleNamespace
        db=SimpleNamespace(cfg=SimpleNamespace(mode='demo'))
        with patch.object(processes,'save_telemetry',return_value=False) as writer:
            processes.state(db,'research','ESPERANDO','Otra ronda',percent=100)
        self.assertTrue(writer.called)

if __name__ == '__main__':
    unittest.main()
