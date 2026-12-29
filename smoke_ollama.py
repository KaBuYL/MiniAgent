"""Optional live integration check. All test conversations use a temporary folder."""
import tempfile
from pathlib import Path
from unittest.mock import patch

import runtime
import storage


def check():
    sid = storage.create("demo")

    def ask(question, expected):
        turn = runtime.chat("demo", sid, question)
        calls = [c for step in turn["steps"] for c in step]
        names = [c["function"]["name"] for c in calls]
        print(question, names, turn["answer"], flush=True)
        assert turn["status"] == "success" and names == expected
        assert all("error" not in call["result"] for call in calls)
        return calls

    ask("查一下北京明天天气，如果下雨帮我加个带伞的待办", ["weather", "todo"])
    items = ask("我有什么待办？", ["todo"])[0]["result"]["items"]
    assert len(items) == 1 and "伞" in items[0]["content"]
    forecast = ask("那后天呢？", ["weather"])[0]["result"]
    assert "北京" in forecast["city"] and forecast["day"] == "后天"
    assert ask("帮我算 (12+3)*4", ["calculator"])[0]["result"]["result"] == 60
    ask("你好，你能做什么？", [])
    assert ask("用搜索工具搜索关键词 Ollama", ["search"])[0]["result"]["hits"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, patch.object(storage, "ROOT", Path(tmp)):
        check()
