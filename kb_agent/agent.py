"""用 LangGraph 编排的知识库 Agent。

流程图：
    rewrite（多轮改写）→ route（判断走知识库还是工单）
        ├─ ticket：调用 ticket_lookup 工具
        └─ retrieve：调用 kb_search 工具 → answer（带引用回答 / 无依据拒答）
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TypedDict

import yaml
from langgraph.graph import END, StateGraph

from . import answer as ans
from .harness import DENIED, NOT_FOUND, OK, Harness, ToolResult
from .ingest import ingest_dir
from .retrieval import Retriever

ROOT = Path(__file__).resolve().parents[1]
FOLLOWUP_HINTS = ("那", "它", "这个", "那个", "呢", "还有", "其他", "其它", "分别")
TICKET_RE = re.compile(r"TK-\d+", re.I)


class State(TypedDict, total=False):
    question: str
    history: list[str]        # 之前的用户问题
    user: dict
    trace_id: str
    query: str                # 改写后用于检索的问题
    route: str
    hits: list
    result: dict


class KBAgent:
    def __init__(self, data_dir: str | Path = ROOT / "data", embedder: str = "auto",
                 use_llm: bool = False, trace_path: str | Path | None = "traces.jsonl",
                 rerank: bool = False):
        data_dir = Path(data_dir)
        self.users = yaml.safe_load((data_dir / "users.yaml").read_text(encoding="utf-8"))
        self.tickets = {t["id"].upper(): t for t in json.loads((data_dir / "tickets.json").read_text(encoding="utf-8"))}
        self.retriever = Retriever.from_files(ingest_dir(data_dir / "docs"), data_dir / "synonyms.yaml", embedder,
                                            rerank)
        self.chat_fn = None
        if use_llm:
            from .llm import chat
            self.chat_fn = chat
        self.harness = Harness(trace_path)
        self._register_tools()
        self.graph = self._build_graph()

    # ---------- 工具 ----------
    def _register_tools(self):
        h = self.harness

        @h.register("kb_search", "在用户有权限的文档中做混合检索")
        def kb_search(user, query, k=5):
            hits = self.retriever.search(query, user.get("department"), k=k)
            return ToolResult(OK, hits)

        @h.register("ticket_lookup", "查询工单状态：只能查看本部门的工单")
        def ticket_lookup(user, ticket_id):
            t = self.tickets.get(ticket_id.upper())
            if t is None:
                return ToolResult(NOT_FOUND, message=f"工单 {ticket_id} 不存在")
            if t["department"] != user.get("department"):
                return ToolResult(DENIED, message=f"工单 {ticket_id} 属于其他部门，你无权查看")
            return ToolResult(OK, t)

    # ---------- 节点 ----------
    def rewrite(self, s: State) -> State:
        """多轮对话：追问（“那 Pro 呢”）缺主语时，把上一轮问题拼进检索词。"""
        q, history = s["question"], s.get("history") or []
        if history and (len(q) <= 10 or any(w in q for w in FOLLOWUP_HINTS)):
            if self.chat_fn:
                prompt = ("把用户的追问改写成一个不依赖上下文、意思完整的问题，只输出改写后的问题。\n"
                          f"上一个问题：{history[-1]}\n追问：{q}")
                query = self.chat_fn([{"role": "user", "content": prompt}]) or q
            else:
                query = f"{history[-1]} {q}"
        else:
            query = q
        self.harness.log(s["trace_id"], "rewrite", question=q, query=query)
        return {"query": query}

    def route(self, s: State) -> State:
        r = "ticket" if TICKET_RE.search(s["question"]) else "kb"
        self.harness.log(s["trace_id"], "route", route=r)
        return {"route": r}

    def ticket(self, s: State) -> State:
        tid = TICKET_RE.search(s["question"]).group(0)
        res = self.harness.call("ticket_lookup", s["user"], s["trace_id"], ticket_id=tid)
        if res.status == OK:
            t = res.data
            text = f"工单 {t['id']}「{t['title']}」当前状态：{t['status']}，负责人 {t['owner']}。"
        else:
            text = res.message
        return {"result": {"text": text, "citations": [], "refused": res.status != OK,
                           "tool_status": res.status, "mode": "tool"}}

    def retrieve(self, s: State) -> State:
        res = self.harness.call("kb_search", s["user"], s["trace_id"], query=s["query"])
        return {"hits": res.data if res.status == OK else []}

    def answer(self, s: State) -> State:
        a = ans.answer(self.retriever.expand(s["query"]), s.get("hits") or [], self.chat_fn,
                       focus=s["question"])
        self.harness.log(s["trace_id"], "answer", refused=a.refused, mode=a.mode,
                         sources=[c["source"] for c in a.citations])
        return {"result": {"text": a.text, "citations": a.citations, "refused": a.refused,
                           "tool_status": OK, "mode": a.mode}}

    def _build_graph(self):
        g = StateGraph(State)
        for name in ("rewrite", "route", "ticket", "retrieve", "answer"):
            g.add_node(name, getattr(self, name))
        g.set_entry_point("rewrite")
        g.add_edge("rewrite", "route")
        g.add_conditional_edges("route", lambda s: s["route"], {"ticket": "ticket", "kb": "retrieve"})
        g.add_edge("retrieve", "answer")
        g.add_edge("ticket", END)
        g.add_edge("answer", END)
        return g.compile()

    # ---------- 对外接口 ----------
    def ask(self, question: str, user_id: str, history: list[str] | None = None) -> dict:
        user = self.users.get(user_id)
        if user is None:
            return {"text": f"未知用户 {user_id}", "citations": [], "refused": True, "tool_status": DENIED}
        trace_id = self.harness.new_trace()
        self.harness.log(trace_id, "start", user=user_id, question=question)
        out = self.graph.invoke({"question": question, "history": history or [],
                                 "user": user, "trace_id": trace_id})
        return out["result"]


class Session:
    """多轮会话：记住本次对话里用户问过的问题。"""

    def __init__(self, agent: KBAgent, user_id: str):
        self.agent, self.user_id, self.history = agent, user_id, []

    def ask(self, question: str) -> dict:
        r = self.agent.ask(question, self.user_id, self.history)
        self.history.append(question)
        return r
