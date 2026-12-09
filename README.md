# EnterpriseKB-Agent｜企业知识库问答与流程 Agent

[![test](https://github.com/leiyummy111/enterprise-kb-agent/actions/workflows/test.yml/badge.svg)](https://github.com/leiyummy111/enterprise-kb-agent/actions/workflows/test.yml)

面向智慧办公、营销服场景的企业知识库 Agent：员工用自然语言提问，Agent 只在**该员工有权限看的文档**里检索，**逐句标注出处**回答；没有依据或越权时直接拒答。工单查询等流程通过工具调用接入，所有调用经过同一个 harness 做权限检查和日志记录。

> 示例数据是虚构公司「星河智造」的员工手册、报销制度、产品资料等，仅用于演示。

## 核心能力

| 能力 | 做法 | 代码 |
| --- | --- | --- |
| 多格式入库 | PDF / Word / 网页 / Markdown；按标题层级切分，每块带“文档 > 章 > 节”路径；超长段落按句子二次切分，相邻块重叠一句；表格逐行转成带表头的文本 | `kb_agent/ingest.py` |
| 混合检索 | BM25（jieba 分词）+ 向量检索，RRF 融合；可选交叉编码器精排；术语同义词表在查询端扩展 | `kb_agent/retrieval.py` |
| 读权限 | 按部门过滤，**在打分之前**把无权文档排除出候选集，不依赖提示词约束模型 | `Retriever.search` |
| 版本冲突 | 同一制度新旧版本同时命中时，以最新版作答并注明旧版不同 | `Retriever.resolve_versions` |
| 带引用回答 / 拒答 | IDF 加权覆盖率作为证据门槛，低于阈值拒答；大模型回答每句必须带 [编号]，不合规退回抽取式回答 | `kb_agent/answer.py` |
| Agent 编排 | LangGraph：多轮改写 → 路由 → 知识检索 / 工单工具 → 回答 | `kb_agent/agent.py` |
| Harness | 工具注册、按部门的调用权限、`ok / denied / not_found / error` 四种状态、JSONL 调用链日志 | `kb_agent/harness.py` |
| 测试 harness | 问答、留出集、无依据拒答、越权读取、多轮交互、工单工具 6 类用例，CI 每次提交自动回归 | `eval/` `tests/` |

## 架构

```text
用户提问 + 身份
   │
   ▼
rewrite ── 追问缺主语时结合上一轮（“那 Pro 呢” → “Nova Pro 的保修期多久”）
   │
   ▼
route ──── 含工单号 ──► ticket_lookup 工具（只能看本部门工单）──► 回答
   │
   └─ 其他 ──► kb_search 工具
                 ├─ 部门权限过滤
                 ├─ BM25 + 向量 → RRF 融合 →（可选）精排
                 └─ 版本冲突处理
                       │
                       ▼
                 answer：证据门槛 → 带引用回答 / 拒答
```

## 快速开始

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -q             # 单元测试 + 评测门禁
python -m eval.run_eval         # 生成 eval/report.md

python -m kb_agent.cli ask carol "一线城市出差住宿标准是多少"
python -m kb_agent.cli ask carol "经销商返点比例是多少"     # 工程部无权查看，拒答
python -m kb_agent.cli ask alice "经销商返点比例是多少"     # 销售部可以查看
python -m kb_agent.cli chat dave                           # 多轮对话
```

演示用户（`data/users.yaml`）：alice 销售部、bob 人力资源部、carol 工程部、dave 客服部。

### 接入大模型

默认是离线抽取式回答，不需要模型，结果可复现。接入本地 Ollama：

```bash
ollama pull qwen3:8b
python -m kb_agent.cli --llm ask carol "年假怎么申请"
python -m eval.run_eval --llm
```

换成 DeepSeek / 通义等 OpenAI 兼容接口，只需设置 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL` 三个环境变量。

### 语义向量与精排（可选）

```bash
pip install sentence-transformers
python -m eval.run_eval --embedder bge --rerank
```

### Docker Compose

```bash
docker compose up -d ollama
docker compose exec ollama ollama pull qwen3:8b
docker compose run --rm agent --llm ask carol "年假有几天"
```

## 评测结果

以下为当前版本在示例语料上的离线结果（`python -m eval.run_eval` 生成）：

生成时间：2026-12-08 16:05　向量后端：tfidf-char-ngram　回答方式：离线抽取式　精排：关

## 检索效果（可回答问题 40 题，含留出集）

| 检索方式 | Recall@1 | Recall@5 | MRR |
| --- | --- | --- | --- |
| 纯 BM25 | 98% | 100% | 0.99 |
| 纯向量 | 98% | 100% | 0.99 |
| 混合（BM25 + 向量） | 98% | 100% | 0.99 |
| 混合 + 同义词表 | 98% | 100% | 0.99 |

## 端到端测试

| 用例类别 | 通过 | 说明 |
| --- | --- | --- |
| 问答正确率（调参集） | 30/30 | 命中答案关键词且引用正确来源 |
| 问答正确率（留出集） | 10/10 | 调参后新写的问题，不参与调参 |
| 无依据拒答 | 5/5 | 知识库没有答案时拒答 |
| 读权限 | 8/8 | 越权泄露 0 次 |
| 多轮交互 | 4/4 | 追问缺主语时结合上一轮 |
| 工单工具 | 5/5 | 区分 ok / denied / not_found |


**怎么看这些数字**

- 示例语料只有 8 份文档，四种检索方式在文档级召回上几乎没有差距；要体现混合检索和精排的价值，需要更大、更相似的语料，这是下一步。
- 证据门槛（`MIN_COVERAGE`）和同义词表是在“调参集”上调出来的；“留出集”是调完之后才写的新问题，用来检查有没有过拟合评测集。
- 调参中发现的失败用例和修复记录：

| 失败用例 | 原因 | 修复 |
| --- | --- | --- |
| “电脑坏了紧急情况打什么电话”被拒答 | 文档写的是“紧急故障…内线 8000”，口语说法匹配不上 | 同义词表加入 紧急情况→紧急故障、电话→内线、坏→故障 |
| “电脑报修的 SLA 是多久”答成报修方式 | 抽取答案时只保留得分最高的一句 | 放宽为保留得分不低于最高分 60% 的句子 |
| “没休完的年假能留到什么时候”被拒答 | 简单关键词覆盖率把“能”“时候”等虚词也算进分母 | 改为按 IDF 加权，并补充停用词 |
| 追问“那 Pro 呢”答成 Mini | 改写后的查询里上一轮的型号权重过高 | 本轮原话中的词权重加倍 |

## 目录

```text
kb_agent/       入库、检索、回答、harness、Agent、命令行
data/docs/      示例文档与权限元数据 _meta.yaml
data/           用户、工单、术语同义词表
eval/           评测用例 cases.yaml、评测脚本、报告
tests/          单元测试与评测门禁
scripts/        生成示例 Word / PDF / 网页文档
```

## 已知局限与后续计划

- 离线模式用字符 n-gram TF-IDF 代替语义向量，能处理字面相近的问题，换说法较大的问题需要打开 `--embedder bge`。
- 权限模型目前是“文档 → 部门”，还没有做到段落级和用户级。
- 多轮改写在离线模式下是规则拼接，接入大模型后由模型改写。
- 下一步：扩充语料做检索方式的区分度对比；加入 LLM-as-Judge 评估回答忠实度；接入企业 IM 机器人。

## License

MIT
