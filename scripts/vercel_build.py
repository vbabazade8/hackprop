"""Vercel build step: fetch the embedding model, check the stored vectors, make the key that signs sessions."""
import secrets
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

(ROOT / "data" / "snapshot.key").write_text(secrets.token_hex(32))
sys.exit(subprocess.run([sys.executable, str(ROOT / "scripts" / "build_index.py"), "--check"], cwd=ROOT).returncode)
