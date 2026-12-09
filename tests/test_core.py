"""单元测试：不需要大模型，CI 里每次提交都会跑。"""
import pytest

from kb_agent.agent import KBAgent, Session
from kb_agent.answer import _valid_citations, answer
from kb_agent.ingest import MAX_CHARS, Block, blocks_to_chunks, parse_markdown, split_long_text
from kb_agent.harness import DENIED, NOT_FOUND, OK


@pytest.fixture(scope="module")
def agent():
    return KBAgent(embedder="tfidf", trace_path=None)


# ---------- 入库 ----------
def test_table_rows_keep_header():
    blocks = parse_markdown("# 表\n\n| 型号 | 售价 |\n| --- | --- |\n| A | 1 元 |\n")
    assert blocks[0].kind == "table_row"
    assert blocks[0].text == "型号: A；售价: 1 元"
    assert blocks[0].heading_path == ["表"]


def test_heading_path_nested():
    blocks = parse_markdown("# 手册\n## 假期\n### 年假\n年假 10 天。\n")
    assert blocks[0].heading_path == ["手册", "假期", "年假"]


def test_long_paragraph_split_with_overlap():
    # 一段 20 句、每句 30 字（共 600 字）的超长段落
    sents = [f"第{i:02d}句" + "内" * 24 + "。" for i in range(20)]
    chunks = blocks_to_chunks([Block(["手册", "长章"], "".join(sents))], "t.md", {})
    assert len(chunks) > 1                                  # 被切成了多块
    prefix = "【手册 > 长章】"
    for c in chunks:
        assert c.text.startswith(prefix)                    # 每块都带标题前缀
        assert len(c.text) - len(prefix) <= MAX_CHARS       # 正文不超过上限（前缀不算）
    for a, b in zip(chunks, chunks[1:]):
        last_sentence = a.text.split("。")[-2] + "。"
        assert b.text[len(prefix):].startswith(last_sentence)  # 相邻块重叠一句
    assert all(s in "".join(c.text for c in chunks) for s in sents)  # 没丢句子


def test_sentence_without_punctuation_hard_cut():
    pieces = split_long_text("字" * 700)
    assert [len(p) for p in pieces] == [MAX_CHARS, MAX_CHARS, 100]


def test_short_paragraphs_unchanged():
    blocks = [Block(["A"], "第一段。"), Block(["A"], "第二段。")]
    chunks = blocks_to_chunks(blocks, "t.md", {})
    assert [c.text for c in chunks] == ["【A】第一段。第二段。"]


def test_all_formats_ingested(agent):
    sources = {c.source for c in agent.retriever.chunks}
    assert {"员工手册.md", "报销制度_2026.docx", "产品FAQ.html", "销售返点政策.pdf"} <= sources


# ---------- 读权限 ----------
def test_restricted_doc_filtered_before_ranking(agent):
    hits = agent.retriever.search("返点比例", "engineering", k=10)
    assert all(h.chunk.source != "销售返点政策.pdf" for h in hits)


def test_authorized_department_can_read(agent):
    hits = agent.retriever.search("返点比例", "sales", k=3)
    assert hits[0].chunk.source == "销售返点政策.pdf"


def test_tool_status_codes(agent):
    tid = agent.harness.new_trace()
    assert agent.harness.call("ticket_lookup", {"department": "hr"}, tid, ticket_id="TK-1003").status == OK
    assert agent.harness.call("ticket_lookup", {"department": "sales"}, tid, ticket_id="TK-1003").status == DENIED
    assert agent.harness.call("ticket_lookup", {"department": "hr"}, tid, ticket_id="TK-0").status == NOT_FOUND
    assert agent.harness.call("no_such_tool", {"department": "hr"}, tid).status == NOT_FOUND


# ---------- 回答 ----------
def test_refuse_without_evidence(agent):
    r = agent.ask("公司食堂周五有什么菜", "carol")
    assert r["refused"] and r["citations"] == []


def test_latest_version_preferred(agent):
    r = agent.ask("报销多少钱需要部门负责人审批", "carol")
    assert "800" in r["text"]
    assert all(c["source"] != "报销制度_2025.docx" or c["outdated"] for c in r["citations"])


def test_citation_validator():
    assert _valid_citations("年假 10 天。[1]", 2)
    assert not _valid_citations("年假 10 天。", 2)          # 没有引用
    assert not _valid_citations("年假 10 天。[3]", 2)       # 引用不存在的证据


def test_llm_output_without_citation_falls_back(agent):
    hits = agent.retriever.search("年假有几天", "engineering")
    a = answer("年假有几天", hits, chat_fn=lambda msgs: "年假有 10 天")  # 模拟模型不标引用
    assert a.mode == "llm-fallback" and "[1]" in a.text


def test_llm_refusal_respected(agent):
    hits = agent.retriever.search("年假有几天", "engineering")
    assert answer("年假有几天", hits, chat_fn=lambda msgs: "无法回答").refused


# ---------- 多轮 ----------
def test_followup_uses_previous_turn(agent):
    s = Session(agent, "dave")
    s.ask("Nova Mini 的保修期多久")
    assert "2 年" in s.ask("那 Pro 呢")["text"]
