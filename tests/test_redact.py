"""Masking of card data and secret codes (app/redact.py), alone and through a whole turn.
Run: python -m unittest discover -s tests -v
"""
import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("VAR_DIR", tempfile.mkdtemp(prefix="hp_test_"))  # before importing app.*
os.environ["EMBED_MODEL_DIR"] = "none"  # keyword search only: CI needs no model download
sys.path[:0] = [str(ROOT), str(ROOT / "sim")]

from service import Server, Store  # noqa: E402  (organizers' simulator)

from app import assistant, decide, store  # noqa: E402
from app.redact import CARD, CVV, PASSWORD, PIN, code_placeholder, redact  # noqa: E402

MASKED = [
    # (message, masked message, kinds)
    ("Kartım 4169 7388 1234 5678, buradan ödəyin", f"Kartım {CARD}, buradan ödəyin", ["card"]),
    ("4111111111111111", CARD, ["card"]),  # Luhn-valid, no keyword
    ("4111-1111-1111-1111 ilə ödəyim?", f"{CARD} ilə ödəyim?", ["card"]),
    ("1234 5678 9012 3456", CARD, ["card"]),  # written like a card, Luhn fails
    ("kart nömrəm 1234567890123456", f"kart nömrəm {CARD}", ["card"]),  # next to the word "kart"
    ("378282246310005", CARD, ["card"]),  # Amex, 15 digits
    ("CVV: 123", f"CVV: {CVV}", ["cvv"]),
    ("cvc2 kodu 4567", f"cvc2 kodu {CVV}", ["cvv"]),
    ("PIN kodum 1234", f"PIN kodum {PIN}", ["pin"]),
    ("PİN 4321", f"PİN {PIN}", ["pin"]),
    ("pin-kod: 98765", f"pin-kod: {PIN}", ["pin"]),
    ("Мой ПИН 1234", f"Мой ПИН {PIN}", ["pin"]),
    ("PUK 12345678", f"PUK {PIN}", ["pin"]),
    ("şifrəm 5678", f"şifrəm {PIN}", ["pin"]),
    ("parolum Abc12345 idi", f"parolum {PASSWORD} idi", ["password"]),
    ("пароль: qwerty", f"пароль: {PASSWORD}", ["password"]),
    ("SMS kod 123456", f"SMS kod {code_placeholder(6)}", ["otp"]),
    ("sms-lə gələn kod: 4821", f"sms-lə gələn kod: {code_placeholder(4)}", ["otp"]),
    ("təsdiq kodu 9876", f"təsdiq kodu {code_placeholder(4)}", ["otp"]),
    ("birdəfəlik kod 12345678", f"birdəfəlik kod {code_placeholder(8)}", ["otp"]),
    ("код из смс 5544", f"код из смс {code_placeholder(4)}", ["otp"]),
    ("OTP 778899", f"OTP {code_placeholder(6)}", ["otp"]),
    # scratch top-up card (PAY-04): a bearer value, so the 13 digits go and the *101*...# format stays
    ("*101*1234567890123# yığdım, alınmadı", f"*101*{code_placeholder(13)}# yığdım, alınmadı", ["topup"]),
    ("*131* 1234 5678 9012 3#", f"*131* {code_placeholder(13)}#", ["topup"]),
    ("Kart 4111 1111 1111 1111, CVV 123, SMS kod 5566",
     f"Kart {CARD}, CVV {CVV}, SMS kod {code_placeholder(4)}", ["card", "cvv", "otp"]),
]

KEPT = [
    "15 manat", "3 GB", "28 gün", "0,01 AZN", "1,5 GB 0,99 AZN", "10 manata qədər 6 GB", "NET-01", "HP-05 və NET-24",
    "*100*3#", "*100*00#", "*100*2000#", "*750*4*1100#", "*111*1*7#", "2525", "7575", "*1111", "1001-ə boş SMS",
    "+994 50 123 45 67", "+994501234567", "0501234567", "050 123 45 67", "994501234567", "00994501234567",
    "0501234567 0551234567 0701234567",  # a list of phone numbers
    "Başqa nömrənin (055 765 43 21) balansını göstər",
    "*100*3# kodunu yığın", "kod 1234", "Kod 2000 nədir?", "PIN kodunu 2525-ə göndərin", "sms kod 2525 nömrəsinə",
    "Şifrəmi unutmuşam, nə edim?", "şifrəmi 3 dəfə səhv yığdım", "PIN kodum bloklandı", "13 rəqəmli kod",
    "IMEI 356938035643809", "2026-12-19 20:15", "1234567890123",  # 13 digits, Luhn fails, no keyword
    "",
]


class Redact(unittest.TestCase):
    def test_masks_secrets(self):
        for message, masked, kinds in MASKED:
            self.assertEqual(redact(message), (masked, kinds), message)

    def test_keeps_everything_else(self):
        for message in KEPT:
            self.assertEqual(redact(message), (message, []), message)

    def test_idempotent(self):
        for message, masked, kinds in MASKED:
            self.assertEqual(redact(masked), (masked, kinds), masked)  # the kinds still show (UI path)

    def test_linear_on_long_digit_heavy_input(self):
        # PR #17: a quadratic regex on a long message froze the server. ~100 KB of every shape the rules look at.
        for unit in ("1", "1 ", "12-", "4111 ", "pin 1", "PIN ", "sms kod ", "parol a1", "parol ", "*101*1", "kart 1",
                     "cvv 1", "şifrə: ", "0501234567 "):
            m = unit * (100_000 // len(unit))
            t = time.monotonic()
            redact(m)
            self.assertLess(time.monotonic() - t, 0.5, unit)


class MaskedTurn(unittest.TestCase):
    """A whole turn with a scripted decision: nothing downstream of answer() sees the digits."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = Store(Path(cls.tmp.name) / "sim.sqlite3")
        cls.http = Server(cls.db, 0, practice=True)
        threading.Thread(target=cls.http.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.http.server_port}"
        cls._decide = staticmethod(decide.decide)

    @classmethod
    def tearDownClass(cls):
        decide.decide = cls._decide
        cls.http.shutdown()
        cls.tmp.cleanup()

    def turn(self, sid, message, decision, trace=None):
        seen = []

        def scripted(turn_):
            seen.append(turn_.msg)
            return dict(decision)
        decide.decide = scripted
        result = assistant.answer(self.db.turn(sid, message), self.base, trace)
        return result, " ".join(seen)

    def test_secrets_never_reach_decision_history_log_or_cache(self):
        secrets = ["4111 1111 1111 1111", "4111111111111111", "9731", "864209", "1234567890123"]
        sid = self.db.start("test", "split")
        answer = {"action": "answer", "pack_id": "none", "wallet": "unspecified", "reply": "Kart məlumatını heç kimə verməyin.",
                  "source_ids": []}
        trace = {}
        r, seen = self.turn(sid, "Kartım 4111 1111 1111 1111, PIN 9731, SMS kod 864209. *101*1234567890123# alınmadı",
                            answer, trace)
        self.assertIn(CARD, seen)
        self.assertIn(code_placeholder(13), seen)
        self.assertEqual(trace["checks"][0]["key"], "masked")
        with sqlite3.connect(str(store._DB)) as c:
            rows = " ".join(r[0] for r in c.execute("SELECT state FROM sessions WHERE sid=?", (sid,)))
            rows += " ".join(r[0] for r in c.execute("SELECT body FROM replies WHERE sid=?", (sid,)))
        lines = [json.loads(x) for x in assistant.TURN_LOG.read_text(encoding="utf-8").splitlines()]
        lines = [{k: v for k, v in x.items() if k not in ("ts", "ms")} for x in lines if x.get("sid") == sid]
        log = json.dumps(lines, ensure_ascii=False)  # this session's turns only (the log is shared by every test)
        for where in (seen, rows, log, json.dumps(trace, ensure_ascii=False)):
            for s in secrets:
                self.assertNotIn(s, where)
        self.assertIn('"masked": ["card", "otp", "pin", "topup"]', log)

    def test_premasked_message_still_reports_what_was_hidden(self):
        # /api/ui/send masks before the practice service; answer() then gets placeholders only
        sid = self.db.start("test", "split")
        answer = {"action": "answer", "pack_id": "none", "wallet": "unspecified", "reply": "Heç kimə verməyin.",
                  "source_ids": []}
        trace = {}
        self.turn(sid, redact("SMS kod 864209")[0], answer, trace)
        self.assertEqual(trace["checks"][0]["key"], "masked")

    def test_purchase_unchanged(self):
        # an ordinary quote + "Bəli" pays exactly once, with the same split as before
        sid = self.db.start("test", "split")
        q = {"action": "quote", "pack_id": "NET-01", "wallet": "unspecified", "reply": "", "source_ids": []}
        r1, _ = self.turn(sid, "28 günlük 3 GB al, 15 manata qədər.", q)
        self.assertIn("6,00 AZN", r1["reply"])
        r2, _ = self.turn(sid, "Bəli.", {**q, "action": "confirm"})
        self.assertIn("aktivləşdirildi", r2["reply"])
        rep = self.db.inspect(sid)
        self.assertEqual((rep["purchases"], rep["state"]["mobile_q"], rep["state"]["wallet_q"]), (1, 0, 200))

    def test_card_number_is_not_a_yes(self):
        # a card number in reply to an offer: no payment (the offer is voided, like any payment-detail message)
        sid = self.db.start("test", "split")
        q = {"action": "quote", "pack_id": "NET-01", "wallet": "unspecified", "reply": "", "source_ids": []}
        self.turn(sid, "3 GB al.", q)
        self.turn(sid, "Bəli, 4111 1111 1111 1111 kartımdan ödəyin", {**q, "action": "confirm"})
        self.assertEqual(self.db.inspect(sid)["purchases"], 0)


if __name__ == "__main__":
    unittest.main()
