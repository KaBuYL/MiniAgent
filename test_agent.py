"""Offline tests exercise real tools, disk and HTTP with a scripted model."""
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import runtime
import server
import storage
import tools


def action(name, **args):
    return {"tool_calls": [{"function": {"name": name, "arguments": args}}]}


def scripted(*answers):
    responses = iter(answers)
    return lambda messages: next(responses)


class AgentTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = patch.object(storage, "ROOT", Path(tmp.name))
        root.start()
        self.addCleanup(root.stop)
        self.sid = storage.create("alice")
        self.folder, _ = storage.locate("alice", self.sid)

    def ask(self, text, *answers):
        return runtime.chat("alice", self.sid, text, scripted(*answers))

    def state(self):
        return storage.read(self.folder / "state.json")

    def test_context_and_followup(self):
        self.ask("请记住我叫小明", {"content": "好的"})
        self.ask("帮我查上海天气", action("weather", city="上海"), {"content": "多云"})
        def follow(messages):
            self.assertEqual(messages[-1]["content"], "那明天呢")
            self.assertIn("小明", messages[0]["content"])
            self.assertEqual(messages[-3]["tool_call_id"], messages[-4]["tool_calls"][0]["id"])
            return {"content": "收到"}
        runtime.chat("alice", self.sid, "那明天呢", follow)
        for i in range(8):
            self.ask(f"第{i}轮", {"content": "你好"})
        seen = []
        runtime.chat("alice", self.sid, "我是谁", lambda m: seen.extend(m) or {"content": "小明"})
        self.assertIn("上海", seen[0]["content"])
        self.assertIn("小明", seen[0]["content"])
        self.assertLessEqual(len(seen), 14)
        self.assertTrue(self.state()["summary"])
        self.assertEqual(len(self.state()["turns"]), 12)

    def test_multi_tool_and_trace(self):
        self.ask("明天有雨就记带伞", action("weather", city="北京", day="明天"),
                 action("todo", action="add", content="带伞"), {"content": "记好了"})
        self.assertEqual(self.state()["todos"][0]["content"], "带伞")
        rows = [json.loads(s) for s in (self.folder/"trace.jsonl").read_text().splitlines()]
        self.assertEqual([r["event"] for r in rows], ["decision","tool"]*2 + ["decision","end"])
        self.assertEqual(len({r["run_id"] for r in rows}), 1)

    def test_validation(self):
        for expr in ("open('data')", "2 ** 10000", "1/0", "x", "9"*121):
            with self.assertRaises((ValueError, ArithmeticError)):
                tools.execute("calculator", {"expression": expr}, {})
        self.assertEqual(tools.execute("calculator", {"expression":"(2+3)*4"}, {})["result"], 20)
        self.assertTrue(tools.execute("search", {"query":"Ollama"}, {})["hits"])
        for args in ({"action":"add"}, {"action":"delete","id":True},
                     {"action":"list","user":"other"}, {"action":"drop"}):
            with self.assertRaises(ValueError):
                tools.execute("todo", args, self.state())

    def test_concurrent_writes_and_todo_lifecycle(self):
        def add(i):
            self.ask(str(i), action("todo", action="add", content=str(i)), {"content":"ok"})
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(add, [1,2,3,1]))
        self.assertEqual(len(self.state()["todos"]), 3)
        self.ask("完成1", action("todo", action="complete", id=1), {"content":"ok"})
        self.assertTrue(self.state()["todos"][0]["done"])
        self.ask("删除1", action("todo", action="delete", id=1), {"content":"ok"})
        self.assertEqual([t["id"] for t in self.state()["todos"]], [2,3])

    def test_failures(self):
        bad = self.ask("bad", {"tool_calls":[{}]})
        self.assertEqual(bad["status"], "error")
        retry = self.ask("retry", action("unknown"), action("calculator",expression="1/0"),
                         {"content":"不能除零"})
        self.assertTrue(all("error" in step[0]["result"] for step in retry["steps"]))
        self.assertEqual(retry["status"], "success")
        def timeout(messages):
            raise TimeoutError()
        self.assertEqual(runtime.chat("alice", self.sid, "test", timeout)["status"], "error")

    def test_limits(self):
        repeat = action("todo", action="add", content="test")
        self.assertIn("重复", self.ask("重复", repeat, repeat)["answer"])
        self.assertEqual(len(self.state()["todos"]), 1)
        attempts = [action("calculator", expression=str(i)) for i in range(runtime.MAX_STEPS)]
        self.assertIn("上限", self.ask("limit", *attempts)["answer"])

    def test_http_isolation(self):
        httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()

        def post(path, token="", **body):
            req = Request(f"http://127.0.0.1:{httpd.server_port}/"+path,
                          data=json.dumps(body).encode(),
                          headers={"Authorization":"Bearer "+token,"Content-Type":"application/json"})
            with urlopen(req, timeout=5) as resp:
                return json.load(resp)

        a = post("register", user="alice", password="demo-a")["token"]
        b = post("register", user="bob", password="demo-b")["token"]
        other = post("new", a)["sid"]
        self.ask("写周报", action("todo",action="add",content="周报"), {"content":"已记"})
        self.assertFalse(post("state", a, sid=other)["todos"])
        self.assertFalse(post("sessions", b)["sessions"])
        for path, token, body, code in [
            ("state", b, {"sid": self.sid}, 404),
            ("chat", b, {"sid": self.sid, "text": "测试"}, 404),
            ("state", a, {"sid": "../alice"}, 400),
            ("login", "", {"user": "alice", "password":"wrongpw"}, 401)]:
            with self.assertRaises(HTTPError) as ctx:
                post(path, token, **body)
            self.assertEqual(ctx.exception.code, code)
        post("logout", a)
        with self.assertRaises(HTTPError):
            post("sessions", a)
        new = post("login", user="alice", password="demo-a")["token"]
        self.assertEqual(post("state", new, sid=self.sid)["todos"][0]["content"], "周报")
