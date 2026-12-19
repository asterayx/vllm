"""Local aggregate health only. No request payloads, client labels or GPU work."""

import json, urllib.request, urllib.error, http.server, pathlib, time, math

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
import re

log = pathlib.Path.home() / "aux-model-services-20261204/ASR.log"
offset = log.stat().st_size
inode = log.stat().st_ino
counts = dict.fromkeys(["2", "4", "5"], 0)


def file_metrics():
    global offset, inode
    info = log.stat()
    if inode != info.st_ino or info.st_size < offset:
        offset = 0
    inode = info.st_ino
    with log.open("rb") as stream:
        stream.seek(offset)
        for _ in range(10000):
            row = stream.readline(8192)
            if not row:
                break
            if len(row) < 8192 and not row.endswith(b"\n"):
                break
            m = re.search(
                rb'"POST /v1/audio/transcriptions HTTP/[0-9.]+" ([245])\d\d\b', row
            )
            if m:
                counts[m[1].decode()] += 1
            offset = stream.tell()
    return [f'xz_file_requests_total{{status="{s}xx"}} {v}' for s, v in counts.items()]


class Probe(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path != "/metrics":
            return self.send_error(404)
        try:
            try:
                r = opener.open("http://127.0.0.1:8000/health", timeout=3)
            except urllib.error.HTTPError as e:
                r = e
            with r:
                data = json.load(r)["services"]
            gateway = 1
        except Exception:
            data = {}
            gateway = 0
        lines = [f"xz_gateway_visible {gateway}"]
        if gateway:
            for name in ("chat", "embedding", "reranker", "asr", "asr_realtime"):
                lines.append(
                    f'xz_backend_ready{{backend="{name}"}} {int(data.get(name) == "ok")}'
                )
        try:
            lines.extend(file_metrics())
        except OSError:
            pass
        body = ("\n".join(lines) + "\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


http.server.HTTPServer(("127.0.0.1", 19138), Probe).serve_forever()
