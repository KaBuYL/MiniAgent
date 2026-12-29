"""Local HTTP entry point. Each tab authenticates with its own bearer token."""
import json
import os
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import runtime
import storage


def api(path, body, token):
    if path in ("/login", "/register"):
        user = body.get("user")
        token = storage.login(user, body.get("password"), path == "/register")
        return {"token": token, "user": user}
    user = storage.authenticate(token, path == "/logout")
    sid = body.get("sid")
    if path == "/logout":
        return {}
    if path == "/new":
        return {"sid": storage.create(user)}
    if path == "/sessions":
        return {"sessions": storage.sessions(user), "model": runtime.MODEL}
    if path == "/state":
        folder, _ = storage.locate(user, sid)
        return storage.read(folder / "state.json")
    if path == "/chat":
        return runtime.chat(user, sid, body.get("text"))
    raise FileNotFoundError("接口不存在")


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, data, mime="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.respond(200, Path(__file__).with_name("index.html").read_bytes(), "text/html")
        else:
            self.send_error(404)

    def do_POST(self):
        status = 200
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 32768 or self.headers.get_content_type() != "application/json":
                raise ValueError("请发送有效的 JSON 请求")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("需要 JSON 对象")
            token = self.headers.get("Authorization", "").removeprefix("Bearer ")
            result = api(self.path, body, token)
        except PermissionError as exc:
            status, result = 401, {"error": str(exc)}
        except FileNotFoundError:
            status, result = 404, {"error": "会话或接口不存在"}
        except ValueError as exc:
            status, result = 400, {"error": str(exc)}
        except Exception:
            traceback.print_exc()
            status, result = 500, {"error": "服务器错误，请查看日志"}
        self.respond(status, runtime.encode(result).encode())


if __name__ == "__main__":
    os.umask(0o077)
    port = int(os.getenv("MINIAGENT_PORT", 8765))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"MiniAgent on http://127.0.0.1:{port} | {runtime.MODEL}", flush=True)
    server.serve_forever()
