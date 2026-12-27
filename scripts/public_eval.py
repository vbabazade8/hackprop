"""Stricter local check of the kit's 10 public cases: state, source recall AND precision, latency.

The kit's check_public.py counts only whether the expected source groups are present. This script also
lists codes outside the expected sources + "allow" list (extras that may cost source points), simple
content hints from the case's "checks", and per-turn latency percentiles.

Usage: python scripts/public_eval.py --kit ~/Downloads/HackProp_Team_Submission_Kit \
           --url http://127.0.0.1:8080/chat --service http://127.0.0.1:8765 [--only P05]
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import httpx


def azn_forms(q: int):
    a, b = divmod(int(q), 100)
    return [f"{a},{b:02d}", f"{a}.{b:02d}"] + ([f"{a} AZN", f"{a} manat"] if b == 0 else [])


def hints(checks, reply):
    """Very rough content checks (the organizers' grading is semantic; this only catches obvious misses)."""
    miss, low = [], reply.lower()
    for c in checks:
        k, _, v = c.partition(":")
        if k in ("azn", "mobile", "wallet") and v and not any(f in reply for f in azn_forms(int(v))):
            miss.append(c)
        elif k == "gb" and f"{v} gb" not in low:
            miss.append(c)
        elif k == "days" and f"{v} gün" not in low and not (v == "7" and "həftəlik" in low):
            miss.append(c)
        elif k == "renew" and "yenilən" not in low:
            miss.append(c)
        elif k == "pct" and f"{v}%" not in reply:
            miss.append(c)
    return miss


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--kit", default=str(Path.home() / "Downloads/HackProp_Team_Submission_Kit"))
    a.add_argument("--url", default="http://127.0.0.1:8080/chat")
    a.add_argument("--service", default="http://127.0.0.1:8765")
    a.add_argument("--only")
    args = a.parse_args()
    kit = Path(args.kit)
    cases = json.loads((kit / "public.json").read_text(encoding="utf-8"))
    fixtures = {f"P{int(x['id']):02d}": x["fixture"] for x in json.loads((kit / "practice_cases.json").read_text(encoding="utf-8"))}
    c = httpx.Client(timeout=25)
    times, n_turns, n_state, n_groups, n_cited, n_extra = [], 0, 0, 0, 0, 0
    for case in cases:
        if args.only and case["id"] != args.only:
            continue
        sid = None
        for i, t in enumerate(case["turns"], 1):
            body = {"message": t["message"], **({"session_id": sid} if sid else {"fixture": fixtures[case["id"]]})}
            turn = c.post(args.service + "/practice/turn", json=body).json()
            sid = turn["session_id"]
            reps = 2 if case["replay_last"] and i == len(case["turns"]) else 1
            for k in range(reps):
                t0 = time.monotonic()
                r = c.post(args.url, json=turn)
                dt = time.monotonic() - t0
                data = r.json()
                ids = data.get("source_ids", [])
                if k == 0:
                    times.append(dt)
                rep = c.post(args.service + "/practice/report", json={"session_id": sid}).json()
                state = dict(rep["state"], purchases=rep["purchases"])
                bad = [key for key, v in t["expected_after"].items() if state.get(key) != v]
                n_turns += 1
                n_state += not bad
                if k:
                    print(f"{case['id']}.{i}R {dt:5.2f}s state {'OK' if not bad else bad}")
                    continue
                need = t["sources"]
                ok_groups = all(set(g) & set(ids) for g in need)
                allowed = {x for g in need for x in g} | set(t["allow"])
                extra = [x for x in ids if x not in allowed]
                n_cited += bool(need)
                n_groups += bool(need) and ok_groups
                n_extra += bool(extra)
                miss = hints(t["checks"], data.get("reply", ""))
                flag = "" if (ok_groups and not extra and not bad and not miss) else "  <--"
                print(f"{case['id']}.{i}  {dt:5.2f}s state {'OK' if not bad else bad}  src {ids} "
                      f"{'' if ok_groups else 'MISSING ' + str(need)} {'EXTRA ' + str(extra) if extra else ''} "
                      f"{'HINTS ' + str(miss) if miss else ''}{flag}")
                print(f"        {t['message'][:70]}\n        > {data.get('reply')}")
    ts = sorted(times)
    print(f"\nstate {n_state}/{n_turns}; source groups {n_groups}/{n_cited}; turns with extra codes {n_extra}/{len(times)}")
    print(f"latency p50 {statistics.median(ts):.2f}s  p95 {ts[max(0, int(len(ts) * .95) - 1)]:.2f}s  max {ts[-1]:.2f}s  "
          f"mean {statistics.mean(ts):.2f}s")


if __name__ == "__main__":
    main()
