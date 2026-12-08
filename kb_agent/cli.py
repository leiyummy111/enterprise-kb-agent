"""命令行入口。

    python -m kb_agent.cli ask carol "年假有几天"            # 单次提问
    python -m kb_agent.cli chat dave                         # 多轮对话
    python -m kb_agent.cli chunks                            # 查看入库切分结果
加 --llm 使用大模型生成回答（默认离线抽取式，不需要模型）；--embedder bge 使用语义向量。
"""
import argparse

from .agent import KBAgent, Session
from .ingest import ingest_dir


def show(r):
    print(r["text"])
    for c in r.get("citations", []):
        flag = "（旧版本）" if c.get("outdated") else ""
        print(f"  [{c['n']}] {c['source']} · {c['title']} · 版本 {c['version']}{flag}")


def main():
    ap = argparse.ArgumentParser(prog="kb_agent")
    ap.add_argument("--llm", action="store_true", help="用大模型生成回答")
    ap.add_argument("--embedder", default="tfidf", choices=["tfidf", "bge", "auto"])
    ap.add_argument("--rerank", action="store_true", help="交叉编码器精排（需 sentence-transformers）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ask"); p.add_argument("user"); p.add_argument("question")
    p = sub.add_parser("chat"); p.add_argument("user")
    sub.add_parser("chunks")
    args = ap.parse_args()

    if args.cmd == "chunks":
        from .agent import ROOT
        for c in ingest_dir(ROOT / "data" / "docs"):
            print(f"{c.id:24} {','.join(c.departments):18} {c.text[:80]}")
        return
    agent = KBAgent(embedder=args.embedder, use_llm=args.llm, rerank=args.rerank)
    if args.cmd == "ask":
        show(agent.ask(args.question, args.user))
    else:
        s = Session(agent, args.user)
        print(f"以 {args.user} 身份对话，输入 exit 退出")
        while (q := input("> ").strip()) not in ("exit", "quit"):
            if q:
                show(s.ask(q))


if __name__ == "__main__":
    main()
