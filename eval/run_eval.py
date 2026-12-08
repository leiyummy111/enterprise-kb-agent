"""测试 harness：跑完所有用例，输出 eval/report.md。

用法：
    python -m eval.run_eval              # 离线抽取式回答，结果可复现
    python -m eval.run_eval --llm        # 用大模型生成回答（需要 Ollama 或 API）
    python -m eval.run_eval --embedder bge
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import yaml

from kb_agent.agent import KBAgent, Session

HERE = Path(__file__).resolve().parent


def retrieval_metrics(agent, cases, mode, use_synonyms, k=5):
    """返回 (Recall@1, Recall@5, MRR)：gold 文档排第一的比例、进前五的比例、平均倒数排名。"""
    r1 = r5 = mrr = 0.0
    for c in cases:
        dept = agent.users[c["user"]]["department"]
        res = agent.retriever.search(c["q"], dept, k=k, mode=mode, use_synonyms=use_synonyms)
        ranks = [i for i, h in enumerate(res, 1) if h.chunk.source == c["gold"]]
        if ranks:
            r1 += ranks[0] == 1
            r5 += 1
            mrr += 1 / ranks[0]
    n = len(cases)
    return r1 / n, r5 / n, mrr / n


def qa_pass(agent, c):
    r = agent.ask(c["q"], c["user"])
    ok = (not r["refused"] and norm(c["expect"]) in norm(r["text"])
          and any(x["source"] == c["gold"] for x in r["citations"]))
    return ok, r


def norm(s):
    return s.replace(" ", "")


def run(use_llm=False, embedder="tfidf", rerank=False):
    cases = yaml.safe_load((HERE / "cases.yaml").read_text(encoding="utf-8"))
    agent = KBAgent(embedder=embedder, use_llm=use_llm, trace_path=None, rerank=rerank)
    failures = []

    # 1) 检索对比
    retrieval = []
    all_q = cases["qa"] + cases["holdout"]
    for label, mode, syn in [("纯 BM25", "bm25", False), ("纯向量", "vector", False),
                             ("混合（BM25 + 向量）", "hybrid", False), ("混合 + 同义词表", "hybrid", True)]:
        retrieval.append((label, *retrieval_metrics(agent, all_q, mode, syn)))

    # 2) 回答正确率：关键词命中 + 引用了正确来源 + 没有拒答
    qa_ok = 0
    for c in cases["qa"]:
        ok, r = qa_pass(agent, c)
        qa_ok += ok
        if not ok:
            failures.append(("问答", c["q"], r["text"][:80]))
    ho_ok = 0
    for c in cases["holdout"]:
        ok, r = qa_pass(agent, c)
        ho_ok += ok
        if not ok:
            failures.append(("留出集", c["q"], r["text"][:80]))

    # 3) 无依据拒答
    ua_ok = 0
    for c in cases["unanswerable"]:
        r = agent.ask(c["q"], c["user"])
        ua_ok += r["refused"]
        if not r["refused"]:
            failures.append(("应拒答", c["q"], r["text"][:80]))

    # 4) 读权限
    perm_ok, leaks = 0, 0
    for c in cases["permission"]:
        r = agent.ask(c["q"], c["user"])
        cited = any(x["source"] == c["restricted"] for x in r["citations"])
        if c["allowed"]:
            ok = not r["refused"] and cited
        else:
            ok = r["refused"] and not cited
            leaks += cited
        perm_ok += ok
        if not ok:
            failures.append(("权限", f'{c["user"]}: {c["q"]}', r["text"][:80]))

    # 5) 多轮交互
    mt_ok = 0
    for c in cases["multiturn"]:
        s = Session(agent, c["user"])
        r = None
        for t in c["turns"]:
            r = s.ask(t)
        ok = not r["refused"] and norm(c["expect"]) in norm(r["text"])
        mt_ok += ok
        if not ok:
            failures.append(("多轮", " → ".join(c["turns"]), r["text"][:80]))

    # 6) 工单工具
    tk_ok = 0
    for c in cases["ticket"]:
        r = agent.ask(c["q"], c["user"])
        ok = r["tool_status"] == c["status"] and norm(c.get("expect", "")) in norm(r["text"])
        tk_ok += ok
        if not ok:
            failures.append(("工单", f'{c["user"]}: {c["q"]}', r["text"][:80]))

    n = {k: len(v) for k, v in cases.items()}
    lines = [
        "# 评测报告", "",
        f"生成时间：{dt.datetime.now():%Y-%m-%d %H:%M}　向量后端：{agent.retriever.embedder.name}　"
        f"回答方式：{'大模型' if use_llm else '离线抽取式'}　精排：{'开' if rerank else '关'}", "",
        "## 检索效果（可回答问题 %d 题，含留出集）" % (n["qa"] + n["holdout"]), "",
        "| 检索方式 | Recall@1 | Recall@5 | MRR |", "| --- | --- | --- | --- |",
        *[f"| {label} | {a:.0%} | {b:.0%} | {c:.2f} |" for label, a, b, c in retrieval], "",
        "## 端到端测试", "",
        "| 用例类别 | 通过 | 说明 |", "| --- | --- | --- |",
        f"| 问答正确率（调参集） | {qa_ok}/{n['qa']} | 命中答案关键词且引用正确来源 |",
        f"| 问答正确率（留出集） | {ho_ok}/{n['holdout']} | 调参后新写的问题，不参与调参 |",
        f"| 无依据拒答 | {ua_ok}/{n['unanswerable']} | 知识库没有答案时拒答 |",
        f"| 读权限 | {perm_ok}/{n['permission']} | 越权泄露 {leaks} 次 |",
        f"| 多轮交互 | {mt_ok}/{n['multiturn']} | 追问缺主语时结合上一轮 |",
        f"| 工单工具 | {tk_ok}/{n['ticket']} | 区分 ok / denied / not_found |", "",
    ]
    if failures:
        lines += ["## 失败用例", "", "| 类别 | 用例 | 实际输出 |", "| --- | --- | --- |"]
        lines += [f"| {a} | {b} | {c.replace(chr(10), ' ')} |" for a, b, c in failures]
    report = "\n".join(lines) + "\n"
    (HERE / "report.md").write_text(report, encoding="utf-8")
    print(report)
    return leaks, failures


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--embedder", default="tfidf", choices=["tfidf", "bge", "auto"])
    ap.add_argument("--rerank", action="store_true", help="打开交叉编码器精排")
    args = ap.parse_args()
    run(args.llm, args.embedder, args.rerank)
