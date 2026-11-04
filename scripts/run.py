"""Start both local services; Ctrl+C cleanly stops both."""
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
python=str(ROOT/'.venv/bin/python') if (ROOT/'.venv/bin/python').exists() else sys.executable
for port in (8018,5178):
    with socket.socket() as s:
        if s.connect_ex(('127.0.0.1',port))==0:
            sys.exit(f'Port {port} is already in use. Kindred may already be running: http://127.0.0.1:5178')
if not (ROOT/'frontend/node_modules/vite').exists():
    sys.exit('Install the frontend first: cd frontend && npm ci')
processes=[]
def cleanup(*_):
    for p in processes:
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGTERM)
    for p in processes:
        try:p.wait(timeout=8)
        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL)
    sys.exit(0)
signal.signal(signal.SIGINT,cleanup)
signal.signal(signal.SIGTERM,cleanup)
try:
    processes.append(subprocess.Popen([python,'-m','uvicorn','backend.main:app','--host','127.0.0.1','--port','8018'],start_new_session=True))
    processes.append(subprocess.Popen(['npm','run','dev'],cwd=ROOT/'frontend',start_new_session=True))
    print('\nKindred → http://127.0.0.1:5178\nAPI docs → http://127.0.0.1:8018/docs\nPress Ctrl+C to stop both services.\n',flush=True)
    while all(p.poll() is None for p in processes):time.sleep(.5)
finally:cleanup()
