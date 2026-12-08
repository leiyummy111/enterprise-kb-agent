"""文档入库：把 PDF / Word / 网页 / Markdown 解析成带标题路径的块（chunk）。

两个关键设计：
1. 按标题层级切分：每个块都带上“文档标题 > 章 > 节”，检索结果脱离原文也看得懂。
2. 表格逐行转文本：每一行都带上表头，例如“型号: Nova Pro；售价: 699 元”，避免切开后丢表头。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

MAX_CHARS = 300  # 一个正文块的最大字数，超过就切开


@dataclass
class Block:
    """解析后的最小单元：一段正文或一行表格。"""
    heading_path: list[str]
    text: str
    kind: str = "text"  # text | table_row


@dataclass
class Chunk:
    id: str
    text: str            # 带标题路径的完整文本，用于检索和展示
    source: str          # 文件名
    title_path: str      # 文档标题 > 章 > 节
    departments: list[str]
    version: str
    family: str          # 同一份制度的不同版本属于同一个 family
    kind: str = "text"
    meta: dict = field(default_factory=dict)


# ---------- 各格式解析器：都输出 Block 列表 ----------

def _table_rows_to_blocks(path_, header, rows):
    out = []
    for r in rows:
        pairs = [f"{h}: {v}" for h, v in zip(header, r) if str(v).strip()]
        out.append(Block(list(path_), "；".join(pairs), "table_row"))
    return out


def parse_markdown(text: str) -> list[Block]:
    blocks, path_, para, table = [], [], [], []

    def flush_para():
        if para:
            blocks.append(Block(list(path_), "".join(para).strip()))
            para.clear()

    def flush_table():
        if table:
            rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in table]
            rows = [r for r in rows if not all(set(c) <= set("-: ") for c in r)]  # 去掉分隔行
            if rows:
                blocks.extend(_table_rows_to_blocks(path_, rows[0], rows[1:]))
            table.clear()

    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            flush_para(); flush_table()
            level = len(m.group(1))
            path_[:] = path_[: level - 1] + [m.group(2).strip()]
        elif line.strip().startswith("|"):
            flush_para(); table.append(line)
        elif not line.strip():
            flush_para(); flush_table()
        else:
            flush_table(); para.append(line.strip())
    flush_para(); flush_table()
    return blocks


def parse_docx(path: Path) -> list[Block]:
    from docx import Document
    doc = Document(str(path))
    blocks, path_ = [], []
    body = doc.element.body
    # 按文档顺序遍历段落和表格
    for child in body.iterchildren():
        tag = child.tag.split("}")[-1]
        if tag == "p":
            from docx.text.paragraph import Paragraph
            p = Paragraph(child, doc)
            text = p.text.strip()
            if not text:
                continue
            style = p.style.name if p.style is not None else ""
            m = re.match(r"(Heading|Title|标题)\s*(\d*)", style)
            if m:
                level = 1 if style.startswith("Title") else int(m.group(2) or 1) + 1
                path_[:] = path_[: level - 1] + [text]
            else:
                blocks.append(Block(list(path_), text))
        elif tag == "tbl":
            from docx.table import Table
            t = Table(child, doc)
            rows = [[c.text.strip() for c in r.cells] for r in t.rows]
            if rows:
                blocks.extend(_table_rows_to_blocks(path_, rows[0], rows[1:]))
    return blocks


def parse_html(path: Path) -> list[Block]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    blocks, path_ = [], []
    for el in soup.body.find_all(["h1", "h2", "h3", "p", "li", "table"]):
        if el.name in ("h1", "h2", "h3"):
            level = int(el.name[1])
            path_[:] = path_[: level - 1] + [el.get_text(strip=True)]
        elif el.name == "table":
            rows = [[c.get_text(strip=True) for c in tr.find_all(["th", "td"])] for tr in el.find_all("tr")]
            if rows:
                blocks.extend(_table_rows_to_blocks(path_, rows[0], rows[1:]))
        elif el.find_parent("table") is None:
            blocks.append(Block(list(path_), el.get_text(strip=True)))
    return blocks


HEADING_RE = re.compile(r"^(第[一二三四五六七八九十\d]+[章节条]|[一二三四五六七八九十]+、|\d+(\.\d+)*\s)")


def parse_pdf(path: Path) -> list[Block]:
    """PDF 没有样式信息，用“第一条 / 一、/ 1.2 ”这类编号识别标题；第一行当文档标题。"""
    from pypdf import PdfReader
    lines = []
    for page in PdfReader(str(path)).pages:
        lines += [l.strip() for l in (page.extract_text() or "").splitlines() if l.strip()]
    if not lines:
        return []
    blocks, path_ = [], [lines[0]]
    for line in lines[1:]:
        if HEADING_RE.match(line) and len(line) <= 20:
            path_ = [path_[0], line]
        else:
            blocks.append(Block(list(path_), line))
    return blocks


PARSERS = {".md": lambda p: parse_markdown(p.read_text(encoding="utf-8")),
           ".docx": parse_docx, ".html": parse_html, ".htm": parse_html, ".pdf": parse_pdf}


# ---------- 把 Block 合并成 Chunk ----------

def blocks_to_chunks(blocks: list[Block], source: str, meta: dict) -> list[Chunk]:
    chunks: list[Chunk] = []

    def emit(path_, text, kind):
        title = " > ".join(path_) if path_ else source
        chunks.append(Chunk(
            id=f"{source}#{len(chunks)}", text=f"【{title}】{text}", source=source, title_path=title,
            departments=list(meta.get("departments", ["all"])), version=str(meta.get("version", "")),
            family=meta.get("family", source), kind=kind))

    buf, buf_path = "", None
    for b in blocks:
        if b.kind == "table_row":
            if buf:
                emit(buf_path, buf, "text"); buf = ""
            emit(b.heading_path, b.text, "table_row")
            continue
        # 同一标题下的段落合并，换标题或超长就切开
        if buf and (b.heading_path != buf_path or len(buf) + len(b.text) > MAX_CHARS):
            emit(buf_path, buf, "text"); buf = ""
        buf_path = b.heading_path
        buf = (buf + b.text) if buf else b.text
    if buf:
        emit(buf_path, buf, "text")
    return chunks


def load_meta(doc_dir: Path) -> dict:
    f = doc_dir / "_meta.yaml"
    return yaml.safe_load(f.read_text(encoding="utf-8")) if f.exists() else {}


def ingest_dir(doc_dir: str | Path) -> list[Chunk]:
    doc_dir = Path(doc_dir)
    meta = load_meta(doc_dir)
    chunks = []
    for path in sorted(doc_dir.iterdir()):
        parser = PARSERS.get(path.suffix.lower())
        if parser is None or path.name.startswith("_"):
            continue
        chunks += blocks_to_chunks(parser(path), path.name, meta.get(path.name, {}))
    return chunks
