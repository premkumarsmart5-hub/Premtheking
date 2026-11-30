"""Push notifications to your phone through ntfy (https://ntfy.sh) - free, no account.

Install the "ntfy" app (Play Store or F-Droid), subscribe to your topic, and every
signal arrives as a normal phone notification even when the dashboard is closed.

The topic name works like a password: anyone who knows it can read the
notifications, so `python main.py notify-setup` makes a long random one.
Only the pair, direction, expiry, price and score are sent - never your login.
"""
import json
import os
import secrets
import threading
import urllib.request
from pathlib import Path

DEFAULT_SERVER = "https://ntfy.sh"


class Notifier:
    def __init__(self, topic=None, server=None, results=None):
        self.topic = topic or os.environ.get("NTFY_TOPIC", "").strip()
        self.server = (server or os.environ.get("NTFY_SERVER", DEFAULT_SERVER)).rstrip("/")
        flag = os.environ.get("NTFY_RESULTS", "1") if results is None else ("1" if results else "0")
        self.results = flag.strip() not in ("0", "false", "no", "")
        self.unverified = os.environ.get("NTFY_UNVERIFIED", "1").strip() not in ("0", "false", "no", "")
        self._warned = False

    @property
    def enabled(self):
        return bool(self.topic)

    def _post(self, payload):
        data = json.dumps({"topic": self.topic, **payload}).encode()
        req = urllib.request.Request(self.server, data=data, method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=8).read()
            return True
        except Exception as e:  # noqa: BLE001 - a failed push must never stop the agent
            if not self._warned:
                print(f"  (push notification failed: {e} - will keep trying)", flush=True)
                self._warned = True
            return False

    def send(self, title, message, priority=3, tags=(), wait=False):
        if not self.enabled:
            return False
        payload = {"title": title, "message": message, "priority": int(priority), "tags": list(tags)}
        if wait:
            return self._post(payload)
        threading.Thread(target=self._post, args=(payload,), daemon=True).start()
        return True

    def signal(self, asset, action, expiry, price, verified=True, extra=""):
        if not verified and not self.unverified:
            return False
        arrow = "▲" if action == "CALL" else "▼"
        title = f"{asset} {arrow} {action} · {expiry} min"
        msg = (f"Price {price:.5f}. Place it on your DEMO now (real {asset[:3]}/{asset[3:]}, not OTC)."
               + ("" if verified else " UNVERIFIED pair - comparison only.") + (f" {extra}" if extra else ""))
        tags = ["chart_with_upwards_trend" if action == "CALL" else "chart_with_downwards_trend"]
        if verified:
            tags.append("white_check_mark")
        return self.send(title, msg, priority=5 if verified else 3, tags=tags)

    def result(self, r: dict, score: str = ""):
        if not self.results:
            return False
        mark = {"WIN": "✔ WIN", "LOSS": "✘ LOSS", "TIE": "= TIE"}.get(r["result"], r["result"])
        title = f"{mark} · {r.get('asset', '')} {r['action']} {r['expiry']} min"
        msg = f"{r['entry']:.5f} → {r['close']:.5f}. {score}"
        tags = ["tada"] if r["result"] == "WIN" else ["x"] if r["result"] == "LOSS" else ["heavy_minus_sign"]
        return self.send(title, msg, priority=2, tags=tags)


def setup(env_path=".env", server=DEFAULT_SERVER):
    """Create (or reuse) a private random topic, save it to .env, send a test push."""
    p = Path(env_path)
    lines = p.read_text().splitlines() if p.exists() else []
    topic = next((ln.split("=", 1)[1].strip() for ln in lines if ln.startswith("NTFY_TOPIC=")), "")
    if not topic:
        topic = "fx-signals-" + secrets.token_hex(8)
        lines.append(f"NTFY_TOPIC={topic}")
        p.write_text("\n".join(lines) + "\n")
    os.environ["NTFY_TOPIC"] = topic
    ok = Notifier(topic, server).send("Forex Signal Agent ✔", "Test notification - push alerts are working.",
                                      priority=4, tags=["bell"], wait=True)
    return topic, ok
