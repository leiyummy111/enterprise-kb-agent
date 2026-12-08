"""把评测集当作回归门禁：任何改动导致越权泄露或通过率下降都会让 CI 失败。"""
from eval.run_eval import run


def test_eval_no_leaks_no_failures():
    leaks, failures = run(use_llm=False, embedder="tfidf")
    assert leaks == 0
    assert failures == [], failures
