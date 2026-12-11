"""CLI guards only; these tests do not start vLLM or use GPU/network."""
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from record_completion_vllm import sampling_segments


class VLLMRecorderTests(unittest.TestCase):
    def test_segments_cover_exact_task_window_without_overlap(self):
        chunks=sampling_segments('train',0,0,100)
        self.assertEqual(len(chunks),15)
        self.assertEqual([x for start,size in chunks for x in range(start,start+size)],list(range(1500)))
        self.assertEqual(sampling_segments('validation',40,60,25),[(40,25),(65,25),(90,10)])
        self.assertEqual(sampling_segments('train',0,13,0),[(0,13)])

    def test_segments_refuse_silent_clamping_or_empty_dataset(self):
        for args in [('test',199,2,0),('train',1500,0,100),('validation',0,-1,0),('train',True,0,100)]:
            with self.subTest(args=args), self.assertRaises(ValueError):sampling_segments(*args)

    def invoke(self, output, *extra):
        return subprocess.run([sys.executable,'-X','utf8',str(ROOT/'scripts/record_completion_vllm.py'),
            '--server-python',sys.executable,'--server-script',str(ROOT/'practice/vllm_local/serve_raw.py'),
            '--split','train','--limit','13','--output',str(output),'--allow-dirty',*extra],
            cwd=ROOT,capture_output=True,timeout=30)

    def test_invalid_sampling_budget_creates_no_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, extra in [('negative',['--limit','-1']),('nonfinite',['--temperature','nan'])]:
                with self.subTest(name=name):
                    output=Path(tmp)/name;result=self.invoke(output,*extra)
                    self.assertNotEqual(result.returncode,0)
                    self.assertFalse(output.exists())

    def test_existing_output_refused_without_modifying_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'existing';output.mkdir();sentinel=output/'evidence.txt';sentinel.write_bytes(b'original')
            result=self.invoke(output)
            self.assertNotEqual(result.returncode,0)
            self.assertEqual(sentinel.read_bytes(),b'original')
            self.assertEqual(list(output.iterdir()),[sentinel])

    def test_occupied_loopback_port_is_never_killed_or_claimed_as_our_server(self):
        with tempfile.TemporaryDirectory() as tmp, socket.socket() as listener:
            listener.bind(('127.0.0.1',0));listener.listen(1)
            output=Path(tmp)/'occupied';result=self.invoke(output,'--port',str(listener.getsockname()[1]))
            self.assertNotEqual(result.returncode,0)
            record=json.loads((output/'run.json').read_text(encoding='utf-8'))
            self.assertEqual(record['status'],'failed')
            self.assertNotIn('server_pid',record)
            self.assertIsNone(record['server_exit_code'])
            self.assertTrue(record['source_unchanged'])
            self.assertTrue(record['server_source_unchanged'])
            self.assertEqual(record['steps'],[])
            self.assertGreater(listener.fileno(),0)


if __name__=='__main__':unittest.main()
