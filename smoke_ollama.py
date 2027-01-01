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


def check_summary():
    """Only the first turn mentions the code. After two merges only the summary can supply it."""
    sid = storage.create("demo")
    folder, _ = storage.locate("demo", sid)
    facts = ["本次展览的项目代号是青柠742。", "地点定在上海。", "展期三天。", "展厅在二楼。",
             "主题是植物摄影。", "门票免费。", "现场提供饮用水。", "入口在东门。", "周一闭馆。",
             "海报用白色。", "有志愿者带队。", "无需预约。", "手册用中文。", "可以拍照。", "禁止闪光灯。"]
    for i, fact in enumerate(facts, 1):
        if i == 11:
            runtime.chat("demo", sid, "请只回复收到。")
            state = storage.read(folder / "state.json")
            assert state["summarized_until"] == 6 and "742" in state["summary"], state["summary"]
        runtime.chat("demo", sid, fact, lambda _: {"content": "好的。"})
    turn = runtime.chat("demo", sid, "这次展览的项目代号是什么？")
    state = storage.read(folder / "state.json")
    print("摘要覆盖轮数", state["summarized_until"], "追问结果", turn["answer"])
    assert state["summarized_until"] == 12 and "742" in state["summary"], state["summary"]
    assert turn["status"] == "success" and "742" in turn["answer"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, patch.object(storage, "ROOT", Path(tmp)):
        check()
        check_summary()
