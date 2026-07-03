"""Window-sniping submitter: fires 3s before cooldown expiry, then every 1.5s.

The team cooldown (300s) is shared and contested; a naive wait+8 retry always
loses the window to a tight queue. This probes once to learn the wait, sleeps
to T-3s, then hammers until 200 or 25 min elapse.

Usage: python submit_sniper.py <file> <note>
"""
import re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solution"))
from common.submit import submit

f, note = sys.argv[1], sys.argv[2]
t_end = time.time() + 25 * 60
while time.time() < t_end:
    r = submit(f, note, force=True)
    if r.get("_status_code") == 200:
        print("SUCCESS", r.get("submission_id"), r.get("score"), flush=True)
        break
    m = re.search(r"Wait (\d+) seconds", str(r.get("detail", "")))
    if m:
        wait = int(m.group(1))
        if wait > 6:
            print(f"window in {wait}s; sniping at T-3", flush=True)
            time.sleep(max(0, wait - 3))
        else:
            time.sleep(1.5)
    else:
        print(f"non-429 failure: {r}", flush=True)
        time.sleep(30)
else:
    print("GAVE UP (25 min)")
