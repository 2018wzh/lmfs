import unittest
from serving.shared_profile import configure,from_environment
from unittest.mock import patch
import os
ARGS=['--gpu-memory-utilization','0.80','--max-model-len','8192','--no-enable-prefix-caching']
class Budget(unittest.TestCase):
    def test_devices(self):
        for total in [19073,20480,32607,40960,81920,81152]:
            cmd,p=configure(ARGS,total)
            self.assertLessEqual(total*p['fraction'],16384)
            self.assertLess(total*p['fraction']+2048,20_000_000_000/2**20)
            self.assertEqual(cmd[cmd.index('--max-num-seqs')+1],'4')
            self.assertEqual(cmd[cmd.index('--max-num-batched-tokens')+1],'4096')
            self.assertIn('--enable-chunked-prefill',cmd)
            self.assertIn('8192',cmd)
        self.assertEqual(configure(ARGS,81920)[1]['fraction'],.20)
        self.assertEqual(configure(ARGS,20480)[1]['fraction'],.80)
    def test_unshared_unchanged(self):
        with patch.dict(os.environ,LMFS_SHARED='0'):
            self.assertEqual(from_environment(ARGS,81920),(ARGS,None))
    def test_refuse_incompatible(self):
        for args in [ARGS+['--kv-cache-memory-bytes','99999'],ARGS+['--max-num-seqs','8'],ARGS+['--no-enable-chunked-prefill']]:
            with self.assertRaises(ValueError):configure(args,81920)
        with self.assertRaises(ValueError):configure(ARGS,16000)
