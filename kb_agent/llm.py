"""模型调用统一入口（OpenAI 兼容接口）。默认连本机 Ollama，换 DeepSeek / 通义只改环境变量。"""
from __future__ import annotations

import os

BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
API_KEY = os.getenv("LLM_API_KEY", "ollama")
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

_client = None


def chat(messages: list[dict], temperature: float = 0) -> str:
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=60)
    resp = _client.chat.completions.create(model=MODEL, messages=messages, temperature=temperature)
    text = resp.choices[0].message.content or ""
    # qwen3 等模型可能输出 <think>…</think> 思考过程，去掉
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()
