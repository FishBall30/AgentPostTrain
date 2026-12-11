import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from agentposttrain.model_assets import verify_model


class ModelAssetTests(unittest.TestCase):
    def test_integrity_and_unmanifested_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); assets=root/'assets';assets.mkdir()
            (assets/'model.safetensors').write_bytes(b'fixture only; not a model')
            manifest={'schema_version':1,'model_id':'fixture','revision':'0'*40,'license':'test',
                      'files':[{'path':'model.safetensors','size_bytes':25,
                                'sha256':hashlib.sha256(b'fixture only; not a model').hexdigest()}]}
            manifest['files'][0]['size_bytes']=(assets/'model.safetensors').stat().st_size
            path=root/'manifest.json';path.write_text(json.dumps(manifest))
            self.assertEqual(verify_model(assets,path)['model_id'],'fixture')
            (assets/'untrusted.py').write_text('')
            with self.assertRaises(ValueError): verify_model(assets,path)
            (assets/'untrusted.py').unlink()
            (assets/'model.safetensors').write_bytes(b'wrong')
            with self.assertRaises(ValueError): verify_model(assets,path)

    def test_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);path=root/'manifest.json'
            path.write_text(json.dumps({'schema_version':1,'files':[{'path':'../escape'}]}))
            with self.assertRaises(ValueError): verify_model(root,path)

if __name__=='__main__': unittest.main()
