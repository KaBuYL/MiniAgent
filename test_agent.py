"""Offline tests exercise real tools, disk and HTTP with a scripted model."""
import io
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

    def model(messages, *, summary=False):
        return {"content": "较早的对话"} if summary else next(responses)
    return model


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

    def seed_history(self, count, *, first=1):
        for i in range(first, first + count):
            self.ask(f"问题[{i}]", {"content": f"回答[{i}]"})

    def test_incremental_summary_across_two_windows(self):
        self.seed_history(9)
        requests = []
        summaries = iter(["方案定为蓝色", "方案定为蓝色，周五交付"])

        def reply(req, timeout):
            body = json.loads(req.data)
            requests.append(body)
            content = "已收到" if "tools" in body else next(summaries)
            return io.BytesIO(json.dumps({"message": {"content": content}}).encode())

        with patch.object(runtime, "urlopen", reply):
            runtime.chat("alice", self.sid, "问题[10]")
            self.assertEqual(len(requests), 1)
            runtime.chat("alice", self.sid, "问题[11]")
            state = self.state()
            self.assertEqual(state["summary"], "方案定为蓝色")
            self.assertEqual(state["summarized_until"], 6)
            self.assertEqual(len(requests), 3)
            self.assertNotIn("tools", requests[1])
            source = requests[1]["messages"][-1]["content"]
            self.assertIn("问题[1]", source)
            self.assertIn("回答[6]", source)
            self.assertNotIn("问题[7]", source)
            messages = requests[2]["messages"]
            self.assertIn("方案定为蓝色", messages[0]["content"])
            self.assertEqual([m["content"] for m in messages if m["role"] == "user"],
                             ["问题[7]", "问题[8]", "问题[9]", "问题[10]", "问题[11]"])
            self.seed_history(5, first=12)
            runtime.chat("alice", self.sid, "问题[17]")
        self.assertEqual(len(requests), 5)
        source = requests[3]["messages"][-1]["content"]
        self.assertIn("方案定为蓝色", source)
        self.assertIn("问题[7]", source)
        self.assertIn("回答[12]", source)
        self.assertNotIn("问题[6]", source)
        self.assertNotIn("问题[13]", source)
        self.assertIn("周五交付", requests[4]["messages"][0]["content"])
        self.assertEqual(self.state()["summarized_until"], 12)
        self.assertEqual(len(self.state()["turns"]), 17)

    def test_length_pressure_and_complete_tool_rounds(self):
        self.ask("旧" * 1600, {"content": "旧答"})
        self.ask("查上海天气", action("weather", city="上海"), {"content": "多云"})
        self.ask("较新" * 750, {"content": "新答"})
        requests = []

        def model(messages, *, summary=False):
            requests.append(messages)
            if summary:
                return {"content": "此前询问旧问题"}
            if messages[-1]["role"] == "user":
                return action("calculator", expression="4*5")
            return {"content": "20"}

        result = runtime.chat("alice", self.sid, "计算" * 800, model)
        self.assertEqual(result["answer"], "20")
        self.assertEqual(self.state()["summarized_until"], 1)
        self.assertEqual(len(requests), 3)
        self.assertIn("旧答", requests[0][-1]["content"])
        self.assertNotIn("查上海天气", requests[0][-1]["content"])
        for messages in requests[1:]:
            ids = [c["id"] for m in messages for c in m.get("tool_calls", [])]
            self.assertEqual(ids, [m["tool_call_id"] for m in messages if m["role"] == "tool"])
            self.assertIn("查上海天气", [m["content"] for m in messages])

    def test_summary_failure_falls_back_and_retries(self):
        self.seed_history(16)
        before = self.state()

        def timeout(messages, *, summary=False):
            if summary:
                raise TimeoutError()
            self.assertIn(before["summary"], messages[0]["content"])
            self.assertEqual(messages[-2]["content"], "回答[16]")
            return {"content": "仍能回复"}

        result = runtime.chat("alice", self.sid, "继续", timeout)
        self.assertEqual(result["answer"], "仍能回复")
        for key in ("summary", "summarized_until"):
            self.assertEqual(self.state()[key], before[key])
        self.ask("下一次", {"content": "成功"})
        self.assertEqual(self.state()["summarized_until"], 13)
        logs = [json.loads(line) for line in (self.folder / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
        events = [row for row in logs if row["event"] == "summary"]
        self.assertEqual([e["status"] for e in events], ["success", "error", "success"])
        self.assertEqual(events[-1]["turns"], 7)
        self.assertGreater(events[-1]["input_chars"], events[-1]["output_chars"])
        self.assertGreaterEqual(events[-1]["elapsed_ms"], 0)

    def test_legacy_history_batches_are_committed_together(self):
        state = self.state()
        state.pop("summarized_until", None)
        state["summary"] = "旧版截断文本"
        state["turns"] = [{"user": f"第{i}题" + "字" * 1400, "steps": [],
                           "answer": "已答", "status": "success"} for i in range(1, 11)]
        storage.save(self.folder / "state.json", state)
        batches = []

        def model(messages, *, summary=False):
            if not summary:
                return {"content": "正常回答"}
            source = messages[-1]["content"]
            self.assertNotIn("旧版截断文本", source)
            batches.append(source)
            return {"content": "中间摘要" if len(batches) == 1 else ""}

        result = runtime.chat("alice", self.sid, "继续", model)
        self.assertEqual(result["answer"], "正常回答")
        self.assertGreater(len(batches), 1)
        self.assertIn("中间摘要", batches[1])
        self.assertEqual(self.state()["summarized_until"], 0)
        self.assertEqual(len(self.state()["turns"]), 11)

    def test_bad_summary_response_does_not_block_chat(self):
        self.seed_history(10)
        def bad_summary(req, timeout):
            if "tools" in json.loads(req.data):
                return io.BytesIO(b'{"message":{"content":"reply"}}')
            return io.BytesIO(b'null')

        with patch.object(runtime, "urlopen", bad_summary):
            result = runtime.chat("alice", self.sid, "continue")
        self.assertEqual(result["answer"], "reply")
        self.assertEqual(self.state()["summarized_until"], 0)

    def test_summary_cannot_execute_tools(self):
        self.seed_history(10)
        def model(messages, *, summary=False):
            return action("todo", action="add", content="误操作") if summary else {"content":"正常"}
        result = runtime.chat("alice", self.sid, "继续", model)
        self.assertEqual(result["answer"], "正常")
        self.assertEqual(self.state()["todos"], [])
        self.assertEqual(self.state()["summarized_until"], 0)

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
        rows = [json.loads(s) for s in (self.folder/"trace.jsonl").read_text(encoding="utf-8").splitlines()]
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
