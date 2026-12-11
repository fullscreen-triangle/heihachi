"""Pretoria Crowd Pullers: the station service.

Friends talking over music, public only while a host is on air. Nothing is
recorded: the audio passes through Icecast to listeners and is gone. When a
show ends, its messages are deleted. Only its tracklist is kept, so the
artists played are known.

Standard library only. Behind Caddy on 127.0.0.1:8780; Icecast on
127.0.0.1:8100 carries the audio (mount /live).
"""

import json
import os
import re
import secrets
import threading
import time
import tomllib
import urllib.request
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
STATE_DIR = Path(os.environ.get("STATION_STATE", "/var/lib/crowdpullers"))
ICECAST = os.environ.get("ICECAST_STATUS", "http://127.0.0.1:8100/status-json.xsl")
MOUNT = "/live"
PORT = int(os.environ.get("STATION_PORT", "8780"))
SOURCE_PASSWORD = os.environ.get("ICECAST_SOURCE_PASSWORD", "")
PUBLIC_HOST = os.environ.get("STATION_HOST", "crowdpullers.groupbench.com")
# Hosts send audio to this TLS port (stunnel -> Icecast). Caddy cannot carry a
# source: Icecast clients send a body of undeclared length.
SOURCE_PORT = int(os.environ.get("SOURCE_PORT", "8443"))
# HOSTS="name:token,name:token". Tokens are compared in constant time.
HOSTS = dict(p.split(":", 1) for p in os.environ.get("HOSTS", "").split(",") if ":" in p)
END_AFTER_S = 300          # a show ends 5 minutes after its source goes away
MESSAGE_GAP_S = 20         # one message per listener address per 20 s
MAX_MESSAGES = 500

CONFIG = tomllib.loads((HERE / "station.toml").read_text(encoding="utf-8"))
try:
    TZ = ZoneInfo(CONFIG.get("timezone", "Europe/Berlin"))
except Exception:                       # no tz database (e.g. Windows without tzdata)
    TZ = datetime.now().astimezone().tzinfo
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def now() -> float:
    return time.time()


def slot_for_today():
    day = DAYS[datetime.now(TZ).weekday()]
    return next((s for s in CONFIG["slots"] if s["day"] == day), None)


class Station:
    def __init__(self):
        self.lock = threading.Condition()
        self.version = 0
        self.live = False            # Icecast has a source on /live
        self.listeners = 0
        self.lost_at = None          # when the source went away
        self.show = None             # {"slot", "title", "host", "started"}
        self.tracks = []             # [{"t", "artist", "title", "by"}]
        self.messages = []           # in memory only, deleted when the show ends
        self.last_meta = None
        self.last_sent = {}          # address -> time, in memory only
        self.past = self._load_past()

    # ---- persistence: tracklists only ----
    def _past_file(self):
        return STATE_DIR / "tracklists.json"

    def _load_past(self):
        try:
            return json.loads(self._past_file().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []

    def _save_past(self):
        f = self._past_file()
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.past, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(f)

    def _changed(self):
        self.version += 1
        self.lock.notify_all()

    # ---- show lifecycle ----
    def _begin(self, slot=None, by="station"):
        slot = slot or slot_for_today()
        self.show = {
            "slot": slot["day"] if slot else None,
            "title": slot["show"] if slot else CONFIG["name"],
            "host": slot.get("host", "") if slot else "",
            "started": now(),
            "by": by,
        }
        self.tracks = []
        self.messages = []
        self.last_meta = None

    def _end(self):
        if self.show and self.tracks:
            self.past.insert(0, {
                "title": self.show["title"],
                "date": datetime.fromtimestamp(self.show["started"], TZ).strftime("%Y-%m-%d"),
                "started": self.show["started"],
                "tracks": [{k: t[k] for k in ("t", "artist", "title")} for t in self.tracks],
            })
            del self.past[200:]
            self._save_past()
        self.show = None
        self.tracks = []
        self.messages = []
        self.last_meta = None
        self.last_sent = {}

    def _add_track(self, artist, title, by):
        artist, title = artist.strip()[:200], title.strip()[:200]
        if not (artist or title):
            return False
        if self.tracks and self.tracks[-1]["artist"] == artist and self.tracks[-1]["title"] == title:
            return False
        self.tracks.append({"t": now(), "artist": artist, "title": title, "by": by})
        return True

    # ---- Icecast ----
    def poll(self):
        while True:
            try:
                with urllib.request.urlopen(ICECAST, timeout=4) as r:
                    data = json.load(r)
                src = data.get("icestats", {}).get("source")
                srcs = src if isinstance(src, list) else ([src] if src else [])
                live = next((s for s in srcs if str(s.get("listenurl", "")).endswith(MOUNT)), None)
            except (OSError, ValueError):
                live = None
            with self.lock:
                changed = False
                is_live = live is not None
                if is_live != self.live:
                    self.live, changed = is_live, True
                if is_live:
                    self.lost_at = None
                    if self.show is None:
                        self._begin()
                        changed = True
                    n = int(live.get("listeners") or 0)
                    if n != self.listeners:
                        self.listeners, changed = n, True
                    meta = (live.get("artist") or "", live.get("title") or "")
                    if meta != self.last_meta and any(meta):
                        self.last_meta = meta
                        artist, title = meta
                        if not artist and " - " in title:
                            artist, title = title.split(" - ", 1)
                        changed |= self._add_track(artist, title, "stream")
                else:
                    if self.listeners:
                        self.listeners, changed = 0, True
                    if self.show and self.lost_at is None:
                        self.lost_at = now()
                    if self.show and self.lost_at and now() - self.lost_at > END_AFTER_S:
                        self._end()
                        changed = True
                if changed:
                    self._changed()
            time.sleep(3)

    # ---- views ----
    def public(self):
        return {
            "name": CONFIG["name"],
            "about": CONFIG.get("about", ""),
            "timezone": CONFIG.get("timezone", "Europe/Berlin"),
            "slots": CONFIG["slots"],
            "today": DAYS[datetime.now(TZ).weekday()],
            "on_air": self.live,
            "listeners": self.listeners,
            "show": self.show,
            "tracks": [{k: t[k] for k in ("t", "artist", "title")} for t in self.tracks],
            "past": self.past[:30],
            "version": self.version,
        }

    def private(self, host):
        s = self.public()
        s["messages"] = self.messages
        s["host"] = host
        s["source"] = {
            "server": PUBLIC_HOST, "port": SOURCE_PORT, "tls": True, "mount": MOUNT,
            "user": "source", "password": SOURCE_PASSWORD,
            "url": f"icecast://source:{SOURCE_PASSWORD}@{PUBLIC_HOST}:{SOURCE_PORT}{MOUNT}",
        }
        return s


STATION = Station()


def host_of(token):
    for name, tok in HOSTS.items():
        if token and secrets.compare_digest(tok, token):
            return name
    return None


class Handler(BaseHTTPRequestHandler):
    server_version = "crowdpullers"
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):   # no access log: listeners' addresses are not kept
        pass

    # ---- helpers ----
    def send(self, code, body=b"", ctype="application/json; charset=utf-8", extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 8192:
            return None
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return None

    def token(self):
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            return auth[7:]
        return (parse_qs(urlparse(self.path).query).get("t") or [""])[0]

    def address(self):
        return (self.headers.get("X-Forwarded-For") or self.client_address[0]).split(",")[0].strip()

    def page(self, name):
        p = HERE / "web" / name
        ctype = {"html": "text/html", "js": "text/javascript", "css": "text/css",
                 "svg": "image/svg+xml"}[name.rsplit(".", 1)[1]] + "; charset=utf-8"
        self.send(200, p.read_bytes(), ctype)

    def events(self, view):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        seen = -1
        try:
            while True:
                with STATION.lock:
                    if STATION.version == seen:
                        STATION.lock.wait(timeout=20)
                    if STATION.version == seen:
                        payload = None
                    else:
                        seen = STATION.version
                        payload = json.dumps(view(), ensure_ascii=False)
                chunk = f"data: {payload}\n\n" if payload else ": keep-alive\n\n"
                self.wfile.write(chunk.encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    # ---- routes ----
    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self.page("index.html")
        if path == "/host":
            return self.page("host.html")
        m = re.fullmatch(r"/static/([a-z0-9-]+\.(?:js|css|svg))", path)
        if m:
            return self.page(m.group(1))
        if path == "/api/state":
            with STATION.lock:
                return self.send(200, STATION.public())
        if path == "/api/events":
            return self.events(STATION.public)
        if path in ("/api/host/state", "/api/host/events"):
            host = host_of(self.token())
            if not host:
                return self.send(401, {"error": "this link is not a host's"})
            if path.endswith("state"):
                with STATION.lock:
                    return self.send(200, STATION.private(host))
            return self.events(lambda: STATION.private(host))
        return self.send(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        data = self.body()
        if data is None:
            return self.send(400, {"error": "unreadable request"})
        if path == "/api/message":
            text = str(data.get("text", "")).strip()[:500]
            name = str(data.get("name", "")).strip()[:40]
            if not text:
                return self.send(400, {"error": "the message is empty"})
            addr = self.address()
            with STATION.lock:
                if not STATION.live or not STATION.show:
                    return self.send(409, {"error": "we are off air: messages reach the hosts only during a show"})
                last = STATION.last_sent.get(addr, 0)
                if now() - last < MESSAGE_GAP_S:
                    return self.send(429, {"error": f"wait {int(MESSAGE_GAP_S - (now() - last)) + 1} s before the next message"})
                STATION.last_sent[addr] = now()
                STATION.messages.append({"id": secrets.token_hex(4), "t": now(), "name": name, "text": text, "done": False})
                del STATION.messages[:-MAX_MESSAGES]
                STATION._changed()
            return self.send(200, {"ok": True})

        host = host_of(self.token())
        if not host:
            return self.send(401, {"error": "this link is not a host's"})
        with STATION.lock:
            if path == "/api/host/show":
                slot = next((s for s in CONFIG["slots"] if s["day"] == data.get("slot")), None)
                if STATION.show:
                    if slot:
                        STATION.show.update(slot=slot["day"], title=slot["show"], host=slot.get("host", ""))
                else:
                    STATION._begin(slot, by=host)
                if data.get("title"):
                    STATION.show["title"] = str(data["title"]).strip()[:80]
            elif path == "/api/host/track":
                if not STATION.show:
                    STATION._begin(by=host)
                if not STATION._add_track(str(data.get("artist", "")), str(data.get("title", "")), host):
                    return self.send(400, {"error": "give an artist or a title (and not the same track twice)"})
            elif path == "/api/host/track/remove":
                i = data.get("index")
                if isinstance(i, int) and 0 <= i < len(STATION.tracks):
                    STATION.tracks.pop(i)
            elif path == "/api/host/message/done":
                for msg in STATION.messages:
                    if msg["id"] == data.get("id"):
                        msg["done"] = not msg["done"]
            elif path == "/api/host/end":
                STATION._end()
            else:
                return self.send(404, {"error": "not found"})
            STATION._changed()
            return self.send(200, STATION.private(host))


def main():
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=STATION.poll, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    server.daemon_threads = True
    print(f"station on 127.0.0.1:{PORT}, {len(HOSTS)} host(s)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
