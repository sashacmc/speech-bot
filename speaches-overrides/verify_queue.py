"""Integration check: concurrent inference, queue logs and peak GPU memory."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import datetime
import json
import re
import shutil
import subprocess as sp
import tempfile
import threading
import time

root = Path(__file__).resolve().parent.parent
report_dir = sorted((root / "backups").glob("inference-queue-*"))[-1]
scratch = Path(tempfile.mkdtemp(prefix="speech-queue-check-"))
samples = []
stop = threading.Event()

def run(args):
    return sp.check_output(args, stderr=sp.PIPE).decode()

def monitor():
    while not stop.is_set():
        try:
            samples.append(int(run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).strip().splitlines()[0]))
        except Exception:
            pass
        stop.wait(.15)

def request(index, mode, duration, barrier):
    endpoint = "translations" if mode == "translation" else "transcriptions"
    args = ["curl", "-sS", "--max-time", "480", "-o", str(scratch / f"response-{index}"),
            "-w", "%{http_code}", f"http://127.0.0.1:8100/v1/audio/{endpoint}",
            "-F", "model=Systran/faster-whisper-medium", "-F", f"file=@{scratch / (str(duration)+'.wav')}"]
    if mode != "translation":
        args += ["-F", "language=ru"]
    if mode == "stream":
        args += ["-F", "stream=true"]
    barrier.wait()
    start = time.monotonic()
    p = sp.run(args, capture_output=True, text=True)
    body = (scratch / f"response-{index}").read_text() if (scratch / f"response-{index}").exists() else ""
    if mode == "stream":
        good = "transcript.text.done" in body
        chars = len(body)
    else:
        try:
            chars = len(json.loads(body).get("text", "").strip())
        except Exception:
            chars = 0
        good = chars > 0
    return dict(id=index, mode=mode, duration=duration, http=p.stdout, seconds=round(time.monotonic()-start,2),
                response_chars=chars, ok=p.returncode == 0 and p.stdout == "200" and good)

try:
    files = sorted((root / "data/audio").glob("*.ogg"))
    assert files
    (scratch / "inputs.txt").write_text("".join(f"file '{p}'\n" for p in files))
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(scratch / "inputs.txt"), "-ar", "16000", "-ac", "1", str(scratch / "source.wav")])
    for duration in [180, 540]:
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-stream_loop", "-1", "-i", str(scratch / "source.wav"), "-t", str(duration), "-ar", "16000", "-ac", "1", str(scratch / f"{duration}.wav")])
    since = datetime.datetime.now(datetime.timezone.utc).isoformat()
    thread = threading.Thread(target=monitor)
    thread.start()
    results = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for modes, duration in [(["normal"]*3, 540), (["stream","translation"],180)]:
            barrier = threading.Barrier(len(modes))
            futures = [pool.submit(request, len(results)+i, mode, duration, barrier) for i,mode in enumerate(modes)]
            rows = [f.result() for f in futures]
            results.extend(rows)
            print(json.dumps(rows), flush=True)
    stop.set()
    thread.join()
    logs = sp.run(["docker", "logs", "--since", since, "speaches"], capture_output=True, text=True)
    log = logs.stdout + logs.stderr
    (report_dir / "integration.log").write_text(log)
    events = re.findall(r"Audio queue: (enqueued|start|finish) id=(\d+)", log)
    pending = []
    active = None
    order_ok = True
    starts = 0
    for event, ticket in events:
        if event == "enqueued":
            pending.append(ticket)
        elif event == "start":
            order_ok &= active is None and bool(pending) and pending[0] == ticket
            active = ticket
            starts += 1
        else:
            order_ok &= active == ticket and bool(pending) and pending[0] == ticket
            active = None
            if pending:
                pending.pop(0)
    order_ok &= active is None and not pending and starts == 5
    output = dict(results=results, peak_mib=max(samples,default=0), fifo_no_overlap=bool(order_ok),
                  oom_in_logs="out of memory" in log.lower(), queue_events=events)
    (report_dir / "integration.json").write_text(json.dumps(output,indent=2))
    print(json.dumps(output),flush=True)
    assert all(r["ok"] for r in results) and order_ok and not output["oom_in_logs"], "Integration failed; inspect report"
finally:
    stop.set()
    shutil.rmtree(scratch)
