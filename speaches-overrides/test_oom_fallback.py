"""Test the exact adaptive helper with lazy fake inference and no GPU."""
import ast
import gc
import logging
from pathlib import Path
import unittest

tree=ast.parse(Path(__file__).with_name("whisper.py").read_text())
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="_transcribe_with_oom_fallback")
namespace=dict(gc=gc,logger=logging.getLogger(__name__))
exec(compile(ast.Module(body=[node],type_ignores=[]),"<fallback>","exec"),namespace)
infer=namespace["_transcribe_with_oom_fallback"]

class FallbackTests(unittest.TestCase):
    def install(self,fail_batches,error="CUDA failed with error out of memory"):
        calls=[]
        class Pipeline:
            def __init__(self,model):
                self.model=model
            def transcribe(self,audio,batch_size,**kwargs):
                calls.append(batch_size)
                def segments():
                    yield "partial" if batch_size in fail_batches else "complete"
                    if batch_size in fail_batches:
                        raise RuntimeError(error)
                return segments(),"info"
        namespace["BatchedInferencePipeline"]=Pipeline
        return calls

    def test_batch4_fast_path(self):
        calls=self.install(set())
        self.assertEqual(infer(object(),object()),(["complete"],"info"))
        self.assertEqual(calls,[4])

    def test_retry_discards_partial_output(self):
        calls=self.install({4})
        self.assertEqual(infer(object(),object()),(["complete"],"info"))
        self.assertEqual(calls,[4,2])

    def test_batch1_fallback(self):
        calls=self.install({4,2})
        self.assertEqual(infer(object(),object()),(["complete"],"info"))
        self.assertEqual(calls,[4,2,1])

    def test_non_oom_is_not_retried(self):
        calls=self.install({4},"invalid audio")
        with self.assertRaisesRegex(RuntimeError,"invalid audio"):
            infer(object(),object())
        self.assertEqual(calls,[4])

    def test_oom_at_batch1_is_reported(self):
        calls=self.install({4,2,1})
        with self.assertRaisesRegex(RuntimeError,"out of memory"):
            infer(object(),object())
        self.assertEqual(calls,[4,2,1])

if __name__=="__main__":
    unittest.main()
