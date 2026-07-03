"""Robust lottery submitter: like submit.py but with a hard network timeout so a
slow 270MB upload to the contended leaderboard never hangs forever. Prints one
line: 'SCORE <x>' | 'COOLDOWN <sec>' | 'TIMEOUT' | 'ERR <msg>'."""
import sys, os, importlib.util
import requests

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # task2/
spec = importlib.util.spec_from_file_location("tc", os.path.join(BASE, "..", "cluster", "team_config.py"))
cfg = importlib.util.module_from_spec(spec); spec.loader.exec_module(cfg)

f = sys.argv[1]
try:
    with open(f, "rb") as fh:
        r = requests.post(f"{cfg.CISPA_LEADERBOARD_URL}/submit/{cfg.TASK_IDS[2]}",
                          headers={"X-API-Key": cfg.CISPA_API_KEY},
                          files={"file": (os.path.basename(f), fh, "application/octet-stream")},
                          timeout=(10, 900))          # 10s connect, 15min read/upload (our upstream is ~0.5MB/s -> 270MB≈9min)
    try:
        b = r.json()
    except Exception:
        b = {"raw": r.text}
    if isinstance(b, dict) and "detail" in b and "too recently" in str(b.get("detail", "")):
        import re
        m = re.search(r"(\d+)\s*second", str(b["detail"]))
        print(f"COOLDOWN {m.group(1) if m else 120}"); sys.exit(0)
    sc = b.get("score") if isinstance(b, dict) else None
    if sc is not None:
        print(f"SCORE {sc}")
    else:
        print(f"ERR {b}")
except requests.exceptions.Timeout:
    print("TIMEOUT")
except Exception as e:
    print(f"ERR {e}")
