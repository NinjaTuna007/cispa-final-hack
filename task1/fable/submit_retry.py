"""Submit with retry-on-429 (parses server wait time). Usage:
   python submit_retry.py <file> <note>
"""
import re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solution"))
from common.submit import submit

f, note = sys.argv[1], sys.argv[2]
for attempt in range(12):
    r = submit(f, note, force=True)
    if r.get("_status_code") == 200:
        print("SUCCESS", r.get("submission_id"), r.get("score"))
        break
    detail = str(r.get("detail", ""))
    m = re.search(r"Wait (\d+) seconds", detail)
    wait = int(m.group(1)) + 8 if m else 90
    print(f"retry in {wait}s ({detail})", flush=True)
    time.sleep(wait)
else:
    print("GAVE UP")
