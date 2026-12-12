"""Actual event-format fixtures only; these scalars are not model results."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from agentposttrain.training_events import export_training_events


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ('torch','transformers','tensorboard')),
                     'actual TensorBoard format control requires the isolated training dependencies')
class TrainingEventTests(unittest.TestCase):
    def test_actual_event_files_flush_and_export_exact_finite_fixture_scalars(self):
        from torch.utils.tensorboard import SummaryWriter
        from transformers.integrations import TensorBoardCallback
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary)
            callback=TensorBoardCallback()
            callback.tb_writer=SummaryWriter(str(base/'events'))
            callback.tb_writer.add_scalar('train/loss',1.25,1,walltime=123456.0)
            callback.tb_writer.add_scalar('eval/loss',.75,2,walltime=123457.0)
            trainer=SimpleNamespace(callback_handler=SimpleNamespace(callbacks=[callback]))
            result=export_training_events(trainer,base/'events',base/'archive')
            exported=json.loads((base/'archive/scalars.json').read_text(encoding='utf8'))
            self.assertEqual(result['event_files'],1)
            self.assertEqual(result['scalar_count'],2)
            self.assertEqual({(s['tag'],s['step'],s['value']) for s in exported['scalars']},
                             {('train/loss',1,1.25),('eval/loss',2,.75)})
            self.assertIsNone(callback.tb_writer)
            for name in exported['events_sha256']:
                self.assertEqual((base/'archive'/name).read_bytes(),(base/'events'/name).read_bytes())

    def test_missing_eval_curve_does_not_claim_complete_training_evidence(self):
        from torch.utils.tensorboard import SummaryWriter
        from transformers.integrations import TensorBoardCallback
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary);callback=TensorBoardCallback()
            callback.tb_writer=SummaryWriter(str(base/'events'))
            callback.tb_writer.add_scalar('train/loss',1.,1)
            trainer=SimpleNamespace(callback_handler=SimpleNamespace(callbacks=[callback]))
            with self.assertRaisesRegex(ValueError,'both actual train/loss and eval/loss'):
                export_training_events(trainer,base/'events',base/'archive')


if __name__=='__main__':unittest.main()
