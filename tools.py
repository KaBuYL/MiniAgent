"""Small registry. The schema exposed to Ollama also validates calls locally."""
import ast
import math
import operator
from datetime import date, timedelta

REGISTRY = {}


def tool(name, description, required=(), **properties):
    def register(fn):
        schema = {"type": "object", "properties": properties,
                  "required": list(required), "additionalProperties": False}
        REGISTRY[name] = (fn, {"name": name, "description": description, "parameters": schema})
        return fn
    return register


def schemas():
    return [{"type": "function", "function": spec} for _, spec in REGISTRY.values()]


def execute(name, args, state):
    if name not in REGISTRY:
        raise ValueError("未知工具，请从已注册工具中选择")
    fn, spec = REGISTRY[name]
    schema = spec["parameters"]
    fields = schema["properties"]
    if not isinstance(args, dict) or args.keys() - fields.keys():
        raise ValueError("工具参数错误，请检查字段名")
    for key in schema["required"]:
        if key not in args:
            raise ValueError(f"缺少参数 {key}")
    for key, value in args.items():
        field = fields[key]
        if field["type"] == "string":
            if not isinstance(value, str) or not value.strip() or len(value) > 300:
                raise ValueError(f"{key} 应为非空短文本")
        elif type(value) is not int:
            raise ValueError(f"{key} 应为整数")
        if "enum" in field and value not in field["enum"]:
            raise ValueError(f"{key} 必须取值于 {field['enum']}")
    return fn(state, **args)


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}


def arithmetic(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = node.value
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = arithmetic(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
    elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
        value = OPS[type(node.op)](arithmetic(node.left), arithmetic(node.right))
    else:
        raise ValueError("仅支持数字、括号和 + - * / // %")
    if abs(value) > 10**18 or not math.isfinite(value):
        raise ValueError("数字超出范围")
    return value


@tool("calculator", "计算四则运算，支持括号。", ["expression"], expression={"type": "string"})
def calculator(state, expression):
    if len(expression) > 120:
        raise ValueError("表达式过长")
    return {"result": arithmetic(ast.parse(expression.strip(), mode="eval").body)}


@tool("weather", "模拟查询城市天气，默认今天。", ["city"], city={"type": "string"},
      day={"type": "string", "enum": ["今天", "明天", "后天"]})
def weather(state, city, day="今天"):
    offset = ["今天", "明天", "后天"].index(day)
    forecast = ["多云 18°C", "小雨 16°C", "晴 23°C"]
    return {"mock": True, "city": city, "day": day,
            "date": str(date.today() + timedelta(days=offset)), "weather": forecast[offset]}


@tool("search", "搜索本地模拟资料库，关键词如 Agent、DeerFlow、Ollama、周报。", ["query"],
      query={"type": "string"})
def search(state, query):
    docs = ["Agent 按需调用工具，将结果放回上下文后继续决策。",
            "DeerFlow 使用中间件处理上下文、工具调用和记忆。",
            "Ollama 可在本地运行模型，按模型能力支持工具调用。",
            "周报模板包括本周进展、存在问题、下周计划。"]
    return {"mock": True, "hits": [d for d in docs if query.strip().lower() in d.lower()]}


@tool("todo", "管理当前会话的待办。add 必须给 content，list 列表，complete 和 delete 必须给 id。"
      "不确定 id 时先 list。", ["action"],
      action={"type": "string", "enum": ["add", "list", "complete", "delete"]},
      content={"type": "string"}, id={"type": "integer"})
def todo(state, action, content=None, id=None):
    items = state["todos"]
    if action == "list":
        return {"items": items}
    if action == "add":
        if not content:
            raise ValueError("添加待办需要 content")
        for item in items:
            if not item["done"] and item["content"] == content.strip():
                return {"existing": item}
        if len(items) >= 50:
            raise ValueError("演示版最多保留 50 项待办")
        item = {"id": state["next_id"], "content": content.strip(), "done": False}
        state["next_id"] += 1
        items.append(item)
        return {"added": item}
    for item in items:
        if item["id"] == id:
            if action == "complete":
                item["done"] = True
                return {"completed": item}
            items.remove(item)
            return {"deleted": item}
    raise ValueError("待办 ID 不存在，请先用 list 确认")
