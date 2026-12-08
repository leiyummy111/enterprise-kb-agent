"""混合检索：BM25（关键词）+ 向量（语义），用 RRF 融合排序，并在检索前做部门权限过滤。

- BM25 擅长精确术语（SLA、P6、TK-1001），向量擅长换个说法的问题，两者互补。
- 术语同义词表在查询端扩展，解决缩写、口语召回不到的问题。
- 权限过滤放在打分之前：没权限的文档根本不进入候选集，不依赖提示词约束模型。
- 同一制度有新旧版本时，优先返回最新版本，并把旧版本标记出来。
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path

import jieba
import yaml
from rank_bm25 import BM25Okapi

from .ingest import Chunk

jieba.setLogLevel(logging.WARNING)

STOPWORDS = set("的 了 是 吗 呢 么 怎么 如何 什么 多少 哪些 哪个 可以 需要 要 我 你 他 在 和 与 及 或 吧 啊 请问 一下 有 没有 几 个 天 呀 能 时候 什么时候 多久 几天 几次 哪天 现在 帮 查 下 处理 办".split())


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in jieba.lcut(text) if t.strip() and t not in STOPWORDS
            and not re.fullmatch(r"[\W_]+", t)]


@dataclass
class Hit:
    chunk: Chunk
    score: float          # 融合后的分数
    coverage: float       # 查询关键词在该块中的覆盖比例，用来判断“有没有依据”
    outdated: bool = False


# ---------- 向量后端：有 sentence-transformers 就用 bge，没有就用字符 n-gram TF-IDF ----------

class TfidfEmbedder:
    """离线可用的轻量“向量”：字符 2~3 gram TF-IDF。不需要下载模型，适合测试和 CI。"""
    name = "tfidf-char-ngram"

    def fit(self, texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), sublinear_tf=True)
        return self.vec.fit_transform(texts)

    def query(self, text):
        return self.vec.transform([text])


class BgeEmbedder:
    """语义向量：BAAI/bge-small-zh-v1.5（需 pip install sentence-transformers，首次运行会下载模型）。"""
    name = "bge-small-zh-v1.5"

    def __init__(self, model="BAAI/bge-small-zh-v1.5"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)

    def fit(self, texts):
        return self.model.encode(texts, normalize_embeddings=True)

    def query(self, text):
        return self.model.encode(["为这个句子生成表示以用于检索相关文章：" + text], normalize_embeddings=True)


def make_embedder(kind: str = "auto"):
    if kind in ("auto", "bge"):
        try:
            return BgeEmbedder()
        except Exception:
            if kind == "bge":
                raise
    return TfidfEmbedder()


class CrossEncoderReranker:
    """可选的精排：用交叉编码器（BAAI/bge-reranker-base）对融合后的候选重新打分。
    需 pip install sentence-transformers；默认关闭，评测用 --rerank 打开对比。"""

    def __init__(self, model="BAAI/bge-reranker-base"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model)

    def scores(self, query, texts):
        return list(self.model.predict([(query, t) for t in texts]))


# ---------- 检索器 ----------

class Retriever:
    def __init__(self, chunks: list[Chunk], synonyms: dict | None = None, embedder: str = "auto",
                 rerank: bool = False):
        self.chunks = chunks
        self.reranker = CrossEncoderReranker() if rerank else None
        self.synonyms = synonyms or {}
        for term in list(self.synonyms) + [v for vs in self.synonyms.values() for v in vs]:
            jieba.add_word(term)
        self.tokens = [tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(self.tokens)
        self.embedder = make_embedder(embedder)
        self.matrix = self.embedder.fit([c.text for c in chunks])

    @classmethod
    def from_files(cls, chunks, synonyms_path: str | Path | None, embedder="auto", rerank=False):
        syn = {}
        if synonyms_path and Path(synonyms_path).exists():
            syn = yaml.safe_load(Path(synonyms_path).read_text(encoding="utf-8")) or {}
        return cls(chunks, syn, embedder, rerank)

    # --- 查询处理 ---
    def expand(self, query: str) -> str:
        """把同义词表里的说法扩展进查询，例如“SLA” → “SLA 服务等级协议”。"""
        extra = [v for k, vs in self.synonyms.items() if k.lower() in query.lower() for v in vs]
        return query + (" " + " ".join(extra) if extra else "")

    @staticmethod
    def allowed(chunk: Chunk, department: str | None) -> bool:
        return "all" in chunk.departments or (department is not None and department in chunk.departments)

    # --- 三种检索方式，评测时可分别比较 ---
    def _bm25_rank(self, q_tokens, idx):
        scores = self.bm25.get_scores(q_tokens)
        return sorted(idx, key=lambda i: -scores[i])

    def _vector_rank(self, query, idx):
        qv = self.embedder.query(query)
        if hasattr(self.matrix, "toarray"):  # 稀疏矩阵（TF-IDF）
            sims = (self.matrix @ qv.T).toarray().ravel()
        else:
            sims = (self.matrix @ qv.T).ravel()
        return sorted(idx, key=lambda i: -sims[i])

    def search(self, query: str, department: str | None, k: int = 5, mode: str = "hybrid",
               use_synonyms: bool = True) -> list[Hit]:
        q = self.expand(query) if use_synonyms else query
        q_tokens = tokenize(q)
        # 1) 权限过滤：先确定这个用户能看的块
        idx = [i for i, c in enumerate(self.chunks) if self.allowed(c, department)]
        if not idx or not q_tokens:
            return []
        # 2) 排序
        if mode == "bm25":
            ranked = self._bm25_rank(q_tokens, idx)
            fused = {i: 1.0 / (r + 1) for r, i in enumerate(ranked)}
        elif mode == "vector":
            ranked = self._vector_rank(q, idx)
            fused = {i: 1.0 / (r + 1) for r, i in enumerate(ranked)}
        else:  # hybrid：Reciprocal Rank Fusion，k=60 是常用默认值
            fused = {}
            for ranked in (self._bm25_rank(q_tokens, idx), self._vector_rank(q, idx)):
                for r, i in enumerate(ranked[:20]):
                    fused[i] = fused.get(i, 0) + 1.0 / (60 + r + 1)
        top = sorted(fused, key=lambda i: -fused[i])[: k * 2]
        if self.reranker is not None and mode == "hybrid":  # 3) 可选精排
            ce = self.reranker.scores(query, [self.chunks[i].text for i in top])
            order = sorted(range(len(top)), key=lambda j: -ce[j])
            fused = {top[j]: 1.0 / (r + 1) for r, j in enumerate(order)}
            top = [top[j] for j in order]
        orig = tokenize(query)  # 覆盖率按用户原话算，同义词只用来判断“是否命中”
        hits = [Hit(self.chunks[i], fused[i], self.coverage(orig, i)) for i in top]
        return self.resolve_versions(hits)[:k]

    def idf(self, token: str) -> float:
        """词越少见权重越高；知识库里从没出现过的词（如“食堂”）权重最高。"""
        return self.bm25.idf.get(token, math.log(len(self.chunks) + 1) + 1)

    def coverage(self, q_tokens, i) -> float:
        """按 IDF 加权的关键词覆盖率：“年假”“SLA”这类信息量大的词决定结果，“公司”这类常见词影响小。
        用作“有没有依据”的门槛：覆盖率低说明知识库里没有讲这件事。"""
        doc = set(self.tokens[i])
        text = self.chunks[i].text.lower()

        def present(t):
            return t in doc or (len(t) >= 2 and t in text)

        # 原词或它的任一同义词出现在块中，都算命中
        syn = {k.lower(): [v.lower() for v in vs] for k, vs in self.synonyms.items()}
        uniq = set(q_tokens)
        found = sum(self.idf(t) for t in uniq if present(t) or any(present(v) for v in syn.get(t, [])))
        return found / max(sum(self.idf(t) for t in uniq), 1e-9)

    def resolve_versions(self, hits: list[Hit]) -> list[Hit]:
        """同一 family 出现多个版本时：最新版本排前面，旧版本标记 outdated 并排到后面。"""
        latest = {}
        for h in hits:
            f = h.chunk.family
            if f not in latest or h.chunk.version > latest[f]:
                latest[f] = h.chunk.version
        for h in hits:
            h.outdated = h.chunk.version < latest[h.chunk.family]
        return sorted(hits, key=lambda h: (h.outdated, -h.score))
