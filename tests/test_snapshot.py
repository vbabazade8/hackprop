"""A chat must survive a move to another serverless instance (app/snapshot.py)."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN = """
import json, sys
sys.path.insert(0, sys.argv[1])
import index
from fastapi.testclient import TestClient
c = TestClient(index.app)
for line in sys.stdin:
    path, body = json.loads(line)
    r = c.post(path, json=body)
    print("@" + json.dumps([r.status_code, r.json()]), flush=True)
"""


class Instance:
    """index.py in its own process with an empty disk, as on Vercel."""

    def __init__(self, key="k" * 32):
        self.dir = tempfile.TemporaryDirectory()
        env = {**os.environ, "VAR_DIR": self.dir.name, "SNAPSHOT_KEY": key, "EMBED_MODEL_DIR": "none", "PYTHONUTF8": "1"}
        for name in ("HP_URL", "PRACTICE_URL"):
            env.pop(name, None)
        self.p = subprocess.Popen([sys.executable, "-W", "ignore", "-c", RUN, str(ROOT)], env=env, text=True, encoding="utf-8",
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def post(self, path, body):
        import json
        self.p.stdin.write(json.dumps([path, body]) + "\n")
        self.p.stdin.flush()
        for line in self.p.stdout:
            if line.startswith("@"):
                return json.loads(line[1:])
        raise RuntimeError("instance died")

    def send(self, message, last=None):
        body = {"message": message, "session_id": last and last["session_id"], "snapshot": last and last["snapshot"], "fixture": "split"}
        return self.post("/api/ui/send", body)

    def close(self):
        self.p.stdin.close()
        self.p.wait(10)
        self.p.stdout.close()
        self.dir.cleanup()


class Snapshot(unittest.TestCase):
    def setUp(self):
        self.a, self.b = Instance(), Instance()
        self.addCleanup(self.a.close)
        self.addCleanup(self.b.close)

    def test_purchase_continues_on_another_instance_and_pays_once(self):
        _, offer = self.a.send("28 günlük 3 GB internet paketi almaq istəyirəm.")
        self.assertTrue(offer["quote"])
        code, done = self.b.send("Bəli, bu bölgü ilə aktiv et.", offer)
        self.assertEqual((code, done["purchases"], done["account"]["mobile_q"], done["account"]["wallet_q"]), (200, 1, 0, 200))
        code, back = self.a.send("bu barede mene birez melumat ver", done)  # the first instance has an older copy
        self.assertEqual((back["purchases"], back["account"]["wallet_q"]), (1, 200))
        self.assertEqual(back["source_ids"][0], "NET-01")
        self.assertNotIn("account_token", str(back))

    def test_changed_or_foreign_snapshot_is_refused(self):
        _, offer = self.a.send("28 günlük 3 GB internet paketi almaq istəyirəm.")
        sig, body = offer["snapshot"].split(".")
        for bad in ("0" * 64 + "." + body, sig + "." + body[:-8] + "AAAAAAA=", "x", "é.é", None, 5):
            self.assertEqual(self.b.send("Bəli", {**offer, "snapshot": bad}), [404, {"error": "no_session"}])
        self.assertEqual(self.b.post("/api/ui/state", {"session_id": "s_other", "snapshot": offer["snapshot"]})[0], 404)
        self.assertEqual(self.b.post("/api/ui/state", {"session_id": offer["session_id"], "snapshot": offer["snapshot"]})[0], 200)


if __name__ == "__main__":
    unittest.main()
