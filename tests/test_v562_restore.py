"""Restore only persistent lab files without stale process metadata."""
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile
from restaurar_estado_laboratorio import restore,REQUIRED

class RestoreStateTests(unittest.TestCase):
    def test_restore_from_previous_full_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);dest=base/'new';dest.mkdir();old=base/'old.zip'
            with ZipFile(old,'w') as z:
                for name in REQUIRED:
                    z.writestr('v561/'+name,name.encode())
                z.writestr('v561/data/worker.json',b'old_pid')
            output=restore(old,dest)
            self.assertEqual(sum(x.startswith('RESTAURADO') for x in output),len(REQUIRED))
            self.assertFalse((dest/'data/worker.json').exists())
            for n in REQUIRED:
                self.assertEqual((dest/n).read_bytes(),n.encode())
            again=restore(old,dest)
            self.assertTrue(all(x.startswith('CONSERVADO') for x in again))

if __name__=='__main__':unittest.main()
