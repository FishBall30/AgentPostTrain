"""Subprocess boundary tests only: no GPU, model, server or training starts."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class JobRecorderTests(unittest.TestCase):
    def invoke(self,output,*args):
        return subprocess.run([sys.executable,'-X','utf8',str(ROOT/'scripts/record_completion_job.py'),
            '--script','train_completion_sft.py','--output',str(output),'--allow-dirty',*args],
            cwd=ROOT,capture_output=True,timeout=30)

    def test_child_cannot_override_owned_output_or_development_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            for flag in ['--output','--output=other','--allow-dirty']:
                with self.subTest(flag=flag):
                    output=Path(tmp)/'job';result=self.invoke(output,'--',flag)
                    self.assertNotEqual(result.returncode,0)
                    self.assertFalse(output.exists());self.assertFalse(output.with_name('job-invocation').exists())

    def test_existing_receipt_is_not_overwritten_and_invalid_timeout_does_not_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'job';receipt=Path(tmp)/'job-invocation';receipt.mkdir()
            sentinel=receipt/'original';sentinel.write_bytes(b'old evidence')
            self.assertNotEqual(self.invoke(output).returncode,0)
            self.assertEqual(sentinel.read_bytes(),b'old evidence');self.assertFalse(output.exists())
            second=Path(tmp)/'second'
            self.assertNotEqual(self.invoke(second,'--timeout','1').returncode,0)
            self.assertFalse(second.exists());self.assertFalse(second.with_name('second-invocation').exists())


if __name__=='__main__':unittest.main()
