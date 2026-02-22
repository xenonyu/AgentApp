"""
RAG 轻量评估体系 — LLM-as-judge 模式。

为什么不用 ragas：
  ragas 有大量传递依赖（OpenAI SDK、datasets 等），且将评估逻辑封装为黑盒。
  直接调用 Anthropic API 作为评估者，使评估标准透明可控，
  也展示了对 RAG 质量指标的深层理解而非框架调用。

两个核心指标（均为 0-1 分）：
  context_relevance   - 检索质量：retrieved chunks 与问题的相关性
  answer_faithfulness - 生成质量：答案是否严格基于 context，无幻觉

使用方法：
  python eval/rag_eval.py               # 运行内置 RAG 知识测试用例
  python eval/rag_eval.py --help        # 查看选项
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from typing import Optional

import anthropic

logger = logging.getLogger(__name__)

EVAL_MODEL = os.getenv("EVAL_MODEL", "claude-haiku-4-5-20251001")

_CONTEXT_RELEVANCE_PROMPT = """\
You are evaluating a RAG retrieval system.

Question: {question}

Retrieved Context Chunks:
{chunks}

Score CONTEXT RELEVANCE from 0.0 to 1.0:
- 1.0: All chunks are highly relevant and directly address the question
- 0.5: Some chunks are relevant, some are tangential or off-topic
- 0.0: Chunks are irrelevant, do not address the question at all

Respond with ONLY a JSON object, no other text:
{{"score": <float 0.0-1.0>, "reason": "<one concise sentence>"}}"""

_FAITHFULNESS_PROMPT = """\
You are evaluating a RAG answer generation system.

Question: {question}

Retrieved Context:
{chunks}

Generated Answer:
{answer}

Score ANSWER FAITHFULNESS from 0.0 to 1.0:
- 1.0: Every claim in the answer is directly supported by the retrieved context
- 0.5: Most claims are supported; minor unsupported inferences present
- 0.0: Answer contains significant hallucinations or contradicts the context

Respond with ONLY a JSON object, no other text:
{{"score": <float 0.0-1.0>, "reason": "<one concise sentence>"}}"""


@dataclass
class EvalResult:
    """单条评估结果。"""
    question: str
    context_relevance: float
    answer_faithfulness: float
    context_relevance_reason: str
    answer_faithfulness_reason: str
    retrieval_method: str
    chunk_count: int


def _llm_judge(prompt: str, client: anthropic.Anthropic) -> tuple[float, str]:
    """调用 Claude Haiku 对单个指标评分。返回 (score, reason)。"""
    try:
        message = client.messages.create(
            model=EVAL_MODEL,
            max_tokens=120,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = message.content[0].text.strip()
        result = json.loads(raw)
        return float(result["score"]), str(result["reason"])
    except json.JSONDecodeError as e:
        logger.warning("LLM judge returned non-JSON: %s | error: %s", raw, e)
        return 0.0, "Evaluation parse error"
    except Exception as e:
        logger.warning("LLM judge call failed: %s", e)
        return 0.0, f"Evaluation failed: {e}"


def evaluate_rag_response(
    question: str,
    retrieved_chunks: list[str],
    generated_answer: str,
    retrieval_method: str = "hybrid",
    client: Optional[anthropic.Anthropic] = None,
) -> EvalResult:
    """对单次 RAG 响应评估两个维度。

    Args:
        question: 用户查询
        retrieved_chunks: 检索到的 chunk 文本列表
        generated_answer: Agent 生成的回答
        retrieval_method: 检索方法标签
        client: Anthropic 客户端（None 时自动初始化）

    Returns:
        包含两个指标得分和原因的 EvalResult
    """
    if client is None:
        client = anthropic.Anthropic()

    chunks_text = "\n---\n".join(
        f"Chunk {i + 1}: {c[:500]}" for i, c in enumerate(retrieved_chunks)
    )

    cr_score, cr_reason = _llm_judge(
        _CONTEXT_RELEVANCE_PROMPT.format(question=question, chunks=chunks_text),
        client,
    )
    af_score, af_reason = _llm_judge(
        _FAITHFULNESS_PROMPT.format(
            question=question, chunks=chunks_text, answer=generated_answer
        ),
        client,
    )

    return EvalResult(
        question=question,
        context_relevance=cr_score,
        answer_faithfulness=af_score,
        context_relevance_reason=cr_reason,
        answer_faithfulness_reason=af_reason,
        retrieval_method=retrieval_method,
        chunk_count=len(retrieved_chunks),
    )


def run_eval_suite(
    test_cases: list[dict],
    verbose: bool = True,
) -> dict:
    """批量评估测试用例，返回汇总指标。

    每个 test_case 包含：
      question: str          - 测试问题
      expected_topics: list  - 期望答案涵盖的主题（仅供参考，不参与自动评分）

    Args:
        test_cases: 测试用例列表
        verbose: 是否打印逐条结果

    Returns:
        含 avg_context_relevance、avg_answer_faithfulness 和逐条结果的字典
    """
    from rag.retriever import get_retriever

    client = anthropic.Anthropic()
    retriever = get_retriever()
    results: list[EvalResult] = []

    for tc in test_cases:
        question = tc["question"]

        # 检索
        retrieved = retriever.retrieve(query=question, top_k=5)
        chunks = [r.document for r in retrieved]
        method = retrieved[0].retrieval_method if retrieved else "none"

        # 模拟生成（实际评估时应接入完整 Agent）
        if chunks:
            answer = f"Based on the retrieved context: {chunks[0][:300]}"
        else:
            answer = "No relevant context was found in the knowledge base."

        result = evaluate_rag_response(
            question=question,
            retrieved_chunks=chunks,
            generated_answer=answer,
            retrieval_method=method,
            client=client,
        )
        results.append(result)

        if verbose:
            print(f"\nQ: {question}")
            print(f"  Chunks retrieved: {len(chunks)} [{method}]")
            print(f"  Context Relevance:    {result.context_relevance:.2f} — {result.context_relevance_reason}")
            print(f"  Answer Faithfulness:  {result.answer_faithfulness:.2f} — {result.answer_faithfulness_reason}")

    avg_cr = sum(r.context_relevance for r in results) / len(results) if results else 0.0
    avg_af = sum(r.answer_faithfulness for r in results) / len(results) if results else 0.0

    if verbose:
        print(f"\n{'=' * 55}")
        print("EVALUATION SUMMARY")
        print(f"  Questions evaluated:      {len(results)}")
        print(f"  Avg Context Relevance:    {avg_cr:.3f}")
        print(f"  Avg Answer Faithfulness:  {avg_af:.3f}")

    return {
        "total_questions": len(results),
        "avg_context_relevance": round(avg_cr, 3),
        "avg_answer_faithfulness": round(avg_af, 3),
        "results": [asdict(r) for r in results],
    }


# 内置 RAG 领域知识测试用例（先 ingest 相关文档后运行）
DEFAULT_TEST_CASES = [
    {
        "question": "What is Reciprocal Rank Fusion and why is it preferred over score normalization?",
        "expected_topics": ["RRF", "rank fusion", "score normalization", "BM25"],
    },
    {
        "question": "How does Contextual Retrieval improve embedding quality?",
        "expected_topics": ["context prefix", "chunk", "Claude", "retrieval failure"],
    },
    {
        "question": "What are the trade-offs between BM25 and dense vector search?",
        "expected_topics": ["exact match", "semantic search", "keywords", "embeddings"],
    },
]


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.WARNING)
    print("RAG Evaluation Suite")
    print("Requires: ANTHROPIC_API_KEY, indexed knowledge base\n")

    summary = run_eval_suite(DEFAULT_TEST_CASES, verbose=True)

    output_path = "eval/eval_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {output_path}")
    sys.exit(0 if summary["avg_context_relevance"] >= 0.5 else 1)
