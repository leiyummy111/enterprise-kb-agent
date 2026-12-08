"""生成带引用的回答，并在没有依据时拒答。

规则：
- 只有覆盖度达到阈值的检索结果才算“证据”；一条证据都没有就拒答，不让模型自由发挥。
- 每句话必须以 [编号] 结尾指向证据；大模型输出不合规就退回到抽取式回答。
- 同一制度新旧版本冲突时，以最新版本作答，同时注明旧版本的不同规定。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .retrieval import Hit, tokenize

MIN_COVERAGE = 0.35  # 证据门槛：IDF 加权覆盖率，阈值由 eval 用例调出（可回答与不可回答之间）
MAX_EVIDENCE = 3
REFUSAL = "抱歉，在你有权限查看的知识库中没有找到可以回答这个问题的依据。"


@dataclass
class Answer:
    text: str
    citations: list[dict] = field(default_factory=list)  # [{"n": 1, "source": ..., "title": ..., "version": ...}]
    refused: bool = False
    mode: str = "offline"


def select_evidence(hits: list[Hit]) -> list[Hit]:
    current = [h for h in hits if not h.outdated and h.coverage >= MIN_COVERAGE][:MAX_EVIDENCE]
    if not current:
        return []
    families = {h.chunk.family for h in current}
    old = [h for h in hits if h.outdated and h.chunk.family in families and h.coverage >= MIN_COVERAGE][:1]
    return current + old


def _cite_list(evidence):
    return [{"n": i + 1, "source": h.chunk.source, "title": h.chunk.title_path,
             "version": h.chunk.version, "outdated": h.outdated} for i, h in enumerate(evidence)]


SENT_RE = re.compile(r"[^。！？；\n]+[。！？；]?")


def _body(h: Hit) -> str:
    return h.chunk.text.split("】", 1)[-1]


def extractive_answer(question: str, evidence: list[Hit], focus: str | None = None) -> Answer:
    """离线模式：从证据中挑出与问题最相关的句子，逐句标注出处。不需要大模型，结果可复现。

    focus 是用户本轮的原话：多轮追问时，本轮出现的词（如“Pro”）权重加倍，避免答成上一轮的对象。
    """
    q = set(tokenize(question))
    f = set(tokenize(focus)) if focus else set()

    def score(s):
        t = set(tokenize(s))
        return (len(q & t) + len(f & t)) / max(len(q) + len(f), 1)

    lines = []
    for n, h in enumerate(evidence, 1):
        if h.outdated:
            continue
        parts = [_body(h)] if h.chunk.kind == "table_row" else [x.strip() for x in SENT_RE.findall(_body(h))]
        for s in parts:
            sc = score(s)
            if sc > 0 and s:
                lines.append((sc, f"{s.rstrip('。；')}。[{n}]"))
    lines.sort(key=lambda x: -x[0])
    best = lines[0][0] if lines else 0
    text = "\n".join(l for sc, l in lines[:3] if sc >= 0.6 * best)
    for n, h in enumerate(evidence, 1):
        if h.outdated:
            text += f"\n注意：旧版（{h.chunk.version}）的规定不同，以上以最新版为准。[{n}]"
    return Answer(text, _cite_list(evidence), False, "offline")


SYSTEM_PROMPT = """你是企业内部知识库助手。严格遵守：
1. 只能根据【证据】回答，不得使用证据以外的知识。
2. 每句话末尾用 [编号] 标注所依据的证据，例如“年假为 10 天。[1]”。
3. 证据不足以回答时，只输出：无法回答
4. 证据中有标注“旧版本”的内容时，以最新版本作答，并用一句话说明旧版本的不同规定。
5. 用简洁的中文回答，不超过 4 句。"""


def _valid_citations(text: str, n_evidence: int) -> bool:
    # “……。[1]” 这种引用写在句号后面的情况，先把引用挪到句号前再分句
    text = re.sub(r"([。！？；])((?:\[\d+\])+)", r"\2\1", text)
    sentences = [s.strip() for s in SENT_RE.findall(text) if s.strip(" 。！？；")]
    if not sentences:
        return False
    for s in sentences:
        nums = [int(x) for x in re.findall(r"\[(\d+)\]", s)]
        if not nums or any(not 1 <= x <= n_evidence for x in nums):
            return False
    return True


def llm_answer(question: str, evidence: list[Hit], chat_fn) -> Answer:
    ev = "\n".join(f"[{i}] (来源: {h.chunk.source}，版本 {h.chunk.version}{'，旧版本' if h.outdated else ''}) {_body(h)}"
                   for i, h in enumerate(evidence, 1))
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"【证据】\n{ev}\n\n【问题】{question}"}]
    text = chat_fn(messages)
    if text.startswith("无法回答"):
        return Answer(REFUSAL, [], True, "llm")
    if not _valid_citations(text, len(evidence)):
        # 模型没按要求标注引用：不冒险展示，退回抽取式回答
        ans = extractive_answer(question, evidence)
        ans.mode = "llm-fallback"
        return ans
    return Answer(text, _cite_list(evidence), False, "llm")


def answer(question: str, hits: list[Hit], chat_fn=None, focus: str | None = None) -> Answer:
    evidence = select_evidence(hits)
    if not evidence:
        return Answer(REFUSAL, [], True, "llm" if chat_fn else "offline")
    a = extractive_answer(question, evidence, focus) if chat_fn is None else llm_answer(question, evidence, chat_fn)
    # 只保留回答里真正引用到的出处
    used = {int(x) for x in re.findall(r"\[(\d+)\]", a.text)}
    a.citations = [c for c in a.citations if c["n"] in used]
    return a
