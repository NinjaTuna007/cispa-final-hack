"""Submit a probe file, blind-retrying through rate-limits. Parses the server's
reported cooldown and fires the instant the window opens, racing other submitters.
Usage: python submit_retry.py <file.pt> [max_minutes]
"""
import os, re, sys, time, requests

BASE = os.environ.get("CISPA_LEADERBOARD_URL", "http://35.192.205.84")
KEY = os.environ.get("CISPA_API_KEY", "")
TASK = "21-fl-audit"
FILE = sys.argv[1]
DEADLINE = time.time() + float(sys.argv[2] if len(sys.argv) > 2 else 40) * 60


def attempt():
    with open(FILE, "rb") as f:
        r = requests.post(f"{BASE}/submit/{TASK}", headers={"X-API-Key": KEY},
                          files={"file": (os.path.basename(FILE), f, "application/octet-stream")},
                          timeout=(10, 120))
    try:
        body = r.json()
    except Exception:
        body = {"raw": r.text}
    return r.status_code, body


n = 0
while time.time() < DEADLINE:
    n += 1
    code, body = attempt()
    if code == 200:
        print(f"SUCCESS on attempt {n}: {body}", flush=True)
        sys.exit(0)
    msg = str(body.get("detail", body))
    m = re.search(r"(\d+)\s*seconds", msg)
    wait = int(m.group(1)) if m else 30
    # fire ~2s before the window opens to race others
    wait = max(2, wait - 2)
    print(f"attempt {n}: {code} '{msg[:80]}' -> sleeping {wait}s", flush=True)
    time.sleep(wait)
print(f"GAVE UP after {n} attempts (deadline reached)", flush=True)
sys.exit(1)
