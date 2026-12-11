"""Standard-library tests of the exact ASGI queue class, without loading models."""
import ast
import asyncio
import logging
from pathlib import Path
import unittest

tree = ast.parse(Path(__file__).with_name("main.py").read_text())
node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_AudioRequestQueueMiddleware")
namespace = dict(asyncio=asyncio, logging=logging)
exec(compile(ast.Module(body=[node], type_ignores=[]), "<queue>", "exec"), namespace)
Queue = namespace["_AudioRequestQueueMiddleware"]
SCOPE = dict(type="http", method="POST", path="/v1/audio/transcriptions")

class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_fifo_exclusion_and_health_bypass(self):
        order = []
        release = asyncio.Event()
        entered = asyncio.Event()
        async def app(scope, receive, send):
            order.append(scope["id"])
            if scope["id"] == 0:
                entered.set()
                await release.wait()
            await asyncio.sleep(.001)
        queue = Queue(app)
        first = asyncio.create_task(queue(dict(SCOPE,id=0),None,None))
        await entered.wait()
        waiting = []
        for i in range(1,5):
            waiting.append(asyncio.create_task(queue(dict(SCOPE,id=i),None,None)))
            await asyncio.sleep(0)
        await queue(dict(type="http",method="GET",path="/health",id="health"),None,None)
        self.assertEqual(order,[0,"health"])
        release.set()
        await asyncio.wait_for(asyncio.gather(first,*waiting),2)
        self.assertEqual(order,[0,"health",1,2,3,4])
        self.assertEqual(queue.depth,0)

    async def test_waiter_cancel(self):
        release = asyncio.Event()
        order = []
        async def app(scope,receive,send):
            order.append(scope["id"])
            if scope["id"] == 0:
                await release.wait()
        queue = Queue(app)
        tasks = []
        for i in range(3):
            tasks.append(asyncio.create_task(queue(dict(SCOPE,id=i),None,None)))
            await asyncio.sleep(0)
        tasks[1].cancel()
        with self.assertRaises(asyncio.CancelledError):
            await tasks[1]
        release.set()
        await asyncio.wait_for(asyncio.gather(tasks[0],tasks[2]),2)
        self.assertEqual(order,[0,2])
        self.assertEqual(queue.depth,0)

    async def test_active_cancel_and_error(self):
        entered = asyncio.Event()
        async def app(scope,receive,send):
            if scope["id"] == "cancel":
                entered.set()
                await asyncio.Event().wait()
            if scope["id"] == "error":
                raise RuntimeError("expected")
        queue = Queue(app)
        task = asyncio.create_task(queue(dict(SCOPE,id="cancel"),None,None))
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        with self.assertRaises(RuntimeError):
            await queue(dict(SCOPE,id="error"),None,None)
        await asyncio.wait_for(queue(dict(SCOPE,id="ok"),None,None),2)
        self.assertEqual(queue.depth,0)
        self.assertFalse(queue.lock.locked())

    async def test_translation_and_stream_held_through_final_send(self):
        release = asyncio.Event()
        started = asyncio.Event()
        order = []
        async def app(scope,receive,send):
            order.append(scope["id"])
            if scope["id"] == "stream":
                started.set()
                await release.wait()
                order.append("stream-final-body")
        queue = Queue(app)
        stream = asyncio.create_task(queue(dict(SCOPE,id="stream"),None,None))
        await started.wait()
        translation = asyncio.create_task(queue(dict(SCOPE,path="/v1/audio/translations",id="translation"),None,None))
        await asyncio.sleep(0)
        self.assertEqual(order,["stream"])
        release.set()
        await asyncio.wait_for(asyncio.gather(stream,translation),2)
        self.assertEqual(order,["stream","stream-final-body","translation"])

if __name__ == "__main__":
    unittest.main()
