"""Agent harness：工具注册、按部门的权限检查、统一的返回状态和调用链日志。

模型（或流程图）只决定“想调哪个工具”，能不能调、调用结果是什么状态，由 harness 决定。
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

OK, DENIED, NOT_FOUND, ERROR = "ok", "denied", "not_found", "error"


@dataclass
class ToolResult:
    status: str      # ok / denied / not_found / error：明确区分“没权限”“查不到”“出错了”
    data: object = None
    message: str = ""


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., ToolResult]
    departments: set[str]  # 允许调用的部门，含 "all" 表示全员


class Harness:
    def __init__(self, trace_path: str | Path | None = "traces.jsonl"):
        self.tools: dict[str, Tool] = {}
        self.trace_path = Path(trace_path) if trace_path else None

    def register(self, name, description, departments=("all",)):
        def wrap(fn):
            self.tools[name] = Tool(name, description, fn, set(departments))
            return fn
        return wrap

    def available(self, department: str) -> list[str]:
        return [t.name for t in self.tools.values() if "all" in t.departments or department in t.departments]

    def call(self, name: str, user: dict, trace_id: str, **kwargs) -> ToolResult:
        start = time.time()
        tool = self.tools.get(name)
        if tool is None:
            result = ToolResult(NOT_FOUND, message=f"没有名为 {name} 的工具")
        elif not ("all" in tool.departments or user.get("department") in tool.departments):
            result = ToolResult(DENIED, message=f"{user.get('department')} 部门无权使用 {name}")
        else:
            try:
                result = tool.fn(user=user, **kwargs)
            except Exception as e:  # 工具异常如实上报，不伪装成“查不到”
                result = ToolResult(ERROR, message=f"{type(e).__name__}: {e}")
        self.log(trace_id, "tool", name=name, args=kwargs, status=result.status,
                 ms=round((time.time() - start) * 1000, 1))
        return result

    def log(self, trace_id: str, step: str, **data):
        if not self.trace_path:
            return
        rec = {"trace": trace_id, "t": round(time.time(), 3), "step": step, **data}
        with self.trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    @staticmethod
    def new_trace() -> str:
        return uuid.uuid4().hex[:8]
