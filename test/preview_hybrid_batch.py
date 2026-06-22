"""批量预览 jieba BM25 + 向量检索 + RRF 的混合召回效果。

运行：
    python test/preview_hybrid_batch.py

说明：
    这是实验评估脚本，不会修改正式 retrieval/hybrid_retriever.py。
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SCRIPT_DIR = Path(__file__).resolve().parent
LAW_DICT_PATH = SCRIPT_DIR / "law_dict.txt"
QUESTIONS_PATH = SCRIPT_DIR / "test_questions.json"
TOP_KS = (1, 3, 6)

_JIEBA_DICT_LOADED = False


@dataclass
class EvalResult:
    question: str
    target_articles: list[str]
    docs: list[Any]
    hits: dict[int, bool]


def _load_jieba(dict_path: Path = LAW_DICT_PATH):
    """加载 jieba 和自定义法律词典。

    自定义词典能让“正当防卫”“交通肇事罪”“第二百六十三条”等法律术语
    被当成完整检索词，减少字符级 BM25 被“犯罪”“处罚”等泛词干扰。
    """
    global _JIEBA_DICT_LOADED

    import jieba

    if not _JIEBA_DICT_LOADED:
        if dict_path.exists():
            jieba.load_userdict(str(dict_path))
        _JIEBA_DICT_LOADED = True
    return jieba


def jieba_tokenize(text: str) -> list[str]:
    """使用搜索引擎模式分词，兼顾长词和可召回的短词。"""
    jieba = _load_jieba()
    tokens = jieba.lcut_for_search(str(text or ""))
    return [token.strip() for token in tokens if token.strip()]


def build_bm25_retriever(docs: list[Any], bm25_k: int = 20):
    """基于 Chroma 全量文档构建 jieba BM25 检索器。"""
    from langchain_community.retrievers import BM25Retriever

    retriever = BM25Retriever.from_documents(docs, preprocess_func=jieba_tokenize)
    retriever.k = bm25_k
    return retriever


def _doc_key(doc: Any) -> str:
    """生成稳定去重 key，避免同一 chunk 被向量和 BM25 重复计入。"""
    metadata = getattr(doc, "metadata", {}) or {}
    page_content = str(getattr(doc, "page_content", "") or "")
    return "|".join(
        [
            str(metadata.get("source", "")),
            str(metadata.get("chapter", "")),
            str(metadata.get("article_no", "")),
            str(metadata.get("chunk_article_end", "")),
            page_content[:120],
        ]
    )


def rrf_fuse(
    ranked_lists: list[list[Any]],
    top_k: int,
    rrf_k: int = 60,
) -> list[Any]:
    """Reciprocal Rank Fusion：融合向量召回和 BM25 召回。

    同一个文档若在两个召回列表里都靠前，会得到更高分；
    这能同时保留语义匹配能力和法律关键词/条号匹配能力。
    """
    score_map: dict[str, float] = {}
    doc_map: dict[str, Any] = {}

    for docs in ranked_lists:
        for rank, doc in enumerate(docs, start=1):
            key = _doc_key(doc)
            doc_map[key] = doc
            score_map[key] = score_map.get(key, 0.0) + 1.0 / (rrf_k + rank)

    ranked_keys = sorted(score_map.keys(), key=lambda key: score_map[key], reverse=True)
    return [doc_map[key] for key in ranked_keys[:top_k]]


def matched_target_articles(doc: Any, target_articles: list[str]) -> set[str]:
    """返回单个文档命中的目标法条集合。

    一个 chunk 可能从 article_no 覆盖到 chunk_article_end，中间包含多条法条，
    所以必须同时检查 metadata 和正文内容，避免把“目标法条在 chunk 中间”的结果误判为未命中。
    """
    metadata = getattr(doc, "metadata", {}) or {}
    article_no = str(metadata.get("article_no", "") or "")
    chunk_article_end = str(metadata.get("chunk_article_end", "") or "")
    page_content = str(getattr(doc, "page_content", "") or "")

    matched = set()
    for target in target_articles:
        if not target:
            continue
        if target in article_no or target in chunk_article_end or target in page_content:
            matched.add(target)
    return matched


def article_hit(doc: Any, target_articles: list[str]) -> bool:
    """判断单个检索结果是否命中任意目标法条。"""
    return bool(matched_target_articles(doc, target_articles))


def _matched_targets_in_docs(docs: list[Any], target_articles: list[str]) -> set[str]:
    matched: set[str] = set()
    for doc in docs:
        matched.update(matched_target_articles(doc, target_articles))
    return matched


def hit_at(docs: list[Any], target_articles: list[str], k: int) -> bool:
    """判断 Top-k 是否覆盖全部目标法条。

    多目标问题例如“抢劫和盗窃有什么区别”，需要同时召回抢劫罪和盗窃罪法条；
    因此这里采用“全部目标法条均命中”作为成功标准。
    """
    required = {target for target in target_articles if target}
    if not required:
        return False
    matched = _matched_targets_in_docs(docs[:k], list(required))
    return required.issubset(matched)


def evaluate_case(
    question: str,
    target_articles: list[str],
    vector_service: Any,
    bm25_retriever: Any,
    vector_k: int,
    final_k: int,
    rrf_k: int,
) -> EvalResult:
    """执行一次混合检索，并计算 Hit@1/3/6。"""
    vector_docs = vector_service.get_vector_docs(question, vector_k)
    bm25_docs = bm25_retriever.invoke(question)
    docs = rrf_fuse([vector_docs, bm25_docs], top_k=final_k, rrf_k=rrf_k)
    hits = {k: hit_at(docs, target_articles, k) for k in TOP_KS}
    return EvalResult(question=question, target_articles=target_articles, docs=docs, hits=hits)


def load_test_questions(path: Path = QUESTIONS_PATH) -> list[dict[str, Any]]:
    """读取批量测试集，兼容 target_article 和 target_articles 两种字段。"""
    with open(path, "r", encoding="utf-8") as file:
        raw_cases = json.load(file)

    cases = []
    for index, item in enumerate(raw_cases, start=1):
        question = str(item.get("question", "")).strip()
        target_articles = item.get("target_articles")
        if target_articles is None and item.get("target_article"):
            target_articles = [item["target_article"]]
        if not question or not isinstance(target_articles, list) or not target_articles:
            raise ValueError(f"第 {index} 条测试数据必须包含 question 和 target_articles")
        cases.append(
            {
                "question": question,
                "target_articles": [str(article).strip() for article in target_articles if str(article).strip()],
            }
        )
    return cases


def _mark(value: bool) -> str:
    return "✅" if value else "❌"


def _snippet(text: str, limit: int = 120) -> str:
    compact = " ".join(str(text or "").split())
    if len(compact) <= limit:
        return compact
    return compact[:limit] + "..."


def print_case_result(index: int, result: EvalResult) -> None:
    print("=" * 88)
    print(f"[{index}] 问题：{result.question}")
    print(f"目标法条：{', '.join(result.target_articles)}")
    print(f"Top-1：{_mark(result.hits[1])}")
    print(f"Top-3：{_mark(result.hits[3])}")
    print(f"Top-6：{_mark(result.hits[6])}")

    for rank, doc in enumerate(result.docs, start=1):
        metadata = getattr(doc, "metadata", {}) or {}
        matched = sorted(matched_target_articles(doc, result.target_articles))
        matched_text = ",".join(matched) if matched else "-"
        print(
            f"\n[{rank}] article_no={metadata.get('article_no', '')} "
            f"chunk_article_end={metadata.get('chunk_article_end', '')} "
            f"matched={matched_text}"
        )
        print(f"正文片段：{_snippet(getattr(doc, 'page_content', ''))}")


def _print_summary(results: list[EvalResult]) -> None:
    total = len(results)
    print("=" * 88)
    print("汇总结果")
    for k in TOP_KS:
        hit_count = sum(1 for result in results if result.hits[k])
        rate = hit_count / total * 100 if total else 0.0
        print(f"Hit@{k}：{rate:.1f}%（{hit_count}/{total}）")


def _build_vector_service():
    """构建向量检索服务，复用项目现有 Chroma 配置和 DashScope Embeddings。"""
    from dotenv import load_dotenv
    from langchain_community.embeddings import DashScopeEmbeddings

    from core import config
    from infra.vector_store import VectorStoreService

    load_dotenv()
    return VectorStoreService(embedding=DashScopeEmbeddings(model=config.embedding_model_name))


def main() -> int:
    from core import config

    cases = load_test_questions()
    vector_service = _build_vector_service()
    all_docs = vector_service.get_all_documents()
    if not all_docs:
        print("Chroma 中没有可评估的文档，请先运行上传入库流程。")
        return 1

    bm25_retriever = build_bm25_retriever(all_docs, bm25_k=config.hybrid_bm25_k)

    print("=== hybrid batch config ===")
    print(
        {
            "docs": len(all_docs),
            "vector_k": config.hybrid_vector_k,
            "bm25_k": config.hybrid_bm25_k,
            "final_k": config.hybrid_final_k,
            "rrf_k": config.hybrid_rrf_k,
            "law_dict": str(LAW_DICT_PATH),
            "questions": str(QUESTIONS_PATH),
        }
    )

    results = []
    for index, case in enumerate(cases, start=1):
        result = evaluate_case(
            question=case["question"],
            target_articles=case["target_articles"],
            vector_service=vector_service,
            bm25_retriever=bm25_retriever,
            vector_k=config.hybrid_vector_k,
            final_k=config.hybrid_final_k,
            rrf_k=config.hybrid_rrf_k,
        )
        results.append(result)
        print_case_result(index, result)

    _print_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
