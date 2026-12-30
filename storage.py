"""Single server process, one writer per conversation."""
import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(os.getenv("MINIAGENT_DATA", Path(__file__).parent / "data"))
auth_lock = threading.Lock()
tokens = {}
locks = {}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    try:
        with tmp:
            json.dump(obj, tmp, ensure_ascii=False, indent=2)
            tmp.flush()
            os.fsync(tmp.fileno())
        # Windows requires closing the temporary file before the atomic replace.
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def login(user, password, register=False):
    if not isinstance(user, str) or not re.fullmatch(r"[\w-]{1,32}", user):
        raise ValueError("用户名需为 1–32 个文字、数字、下划线或短横线")
    if not isinstance(password, str) or not 6 <= len(password) <= 128:
        raise ValueError("密码长度应为 6–128 个字符")
    account = ROOT / user / "account.json"
    with auth_lock:
        if register:
            if account.exists():
                raise ValueError("该账号已注册")
            account.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            salt = secrets.token_hex(16)
        else:
            if not account.exists():
                raise PermissionError("账号或密码错误")
            saved = read(account)
            salt = saved["salt"]
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 600000).hex()
        if register:
            save(account, {"salt": salt, "digest": digest})
        elif not hmac.compare_digest(digest, saved["digest"]):
            raise PermissionError("账号或密码错误")
        token = secrets.token_urlsafe(32)
        tokens[token] = (user, time.time() + 86400)
        return token


def authenticate(token, logout=False):
    with auth_lock:
        user, expires = tokens.get(token, (None, 0))
        if logout or expires <= time.time():
            tokens.pop(token, None)
        if not user or expires <= time.time():
            raise PermissionError("请重新登录")
        return user


def create(user):
    sid = secrets.token_hex(16)
    folder = ROOT / user / "sessions" / sid
    folder.mkdir(parents=True)
    save(folder / "state.json", {"id": sid, "title": "新对话", "updated": time.time(),
          "turns": [], "summary": "", "summarized_until": 0,
          "memory": {}, "todos": [], "next_id": 1})
    return sid


def sessions(user):
    result = []
    for path in (ROOT / user / "sessions").glob("*/state.json"):
        state = read(path)
        result.append({k: state[k] for k in ("id", "title", "updated")})
    return sorted(result, key=lambda s: s["updated"], reverse=True)


def locate(user, sid):
    if not isinstance(sid, str) or not re.fullmatch("[0-9a-f]{32}", sid):
        raise ValueError("会话编号无效")
    folder = ROOT / user / "sessions" / sid
    if not (folder / "state.json").is_file():
        raise FileNotFoundError("会话不存在")
    with auth_lock:
        return folder, locks.setdefault(folder, threading.Lock())
