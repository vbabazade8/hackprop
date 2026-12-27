"""Run the demo locally: the account simulator and the chat. Then open http://127.0.0.1:8000

Usage: python run.py [port]
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORT = sys.argv[1] if len(sys.argv) > 1 else "8000"
SIM_PORT = str(int(PORT) + 1)

(ROOT / "var").mkdir(exist_ok=True)
if not (ROOT / "models" / "multilingual-e5-small" / "model_u8.onnx").is_file():
    print("The embedding model is not here yet, so search uses keywords only. "
          "Get it once (about 470 MB) with: python scripts/build_index.py")
url = f"http://127.0.0.1:{SIM_PORT}"
sim = subprocess.Popen([sys.executable, "sim/service.py", "--port", SIM_PORT, "--db", "var/practice.sqlite3"], cwd=ROOT)
try:
    print(f"Open http://127.0.0.1:{PORT}  (Ctrl+C to stop)", flush=True)
    subprocess.run([sys.executable, "-m", "uvicorn", "app.main:app", "--port", PORT, "--log-level", "warning"], cwd=ROOT,
                   env={**os.environ, "HP_URL": url, "PRACTICE_URL": url})
except KeyboardInterrupt:
    pass
finally:
    sim.terminate()
