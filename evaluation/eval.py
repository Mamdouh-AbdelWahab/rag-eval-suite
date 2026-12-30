import sys
import math
import os
import json
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# Add parent directory to path so we can import implementation
sys.path.insert(0, str(Path(__file__).parent.parent))

from implementation.answer import answer_question
from evaluation.test import TestQuestion, load_tests

load_dotenv(override=True)

gemini_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
judge = OpenAI(base_url=gemini_url, api_key=os.getenv("GEMINI_API_KEY"))
judge_model = "gemini-3.5-flash"

def calculate_mrr(keyword: str, retrieved_docs: list) -> float:
    """
    Mean Reciprocal Rank: 1 / rank of first doc containing keyword.
    If keyword not found in any doc, return 0.0.
    """

    keyword_lower = keyword.lower()
    
    for rank, doc in enumerate(retrieved_docs, start=1):
        if keyword_lower in doc.page_content.lower():
            return 1.0 / rank
    
    return 0.0

def calculate_dcg(relevances: list, k: int) -> float:
    """Discounted Cumulative Gain."""

    dcg = 0.0

    for i in range(min(k, len(relevances))):
        dcg += relevances[i] / math.log2(i + 2)  # i+2 because rank starts at 1

    return dcg


def calculate_ndcg(keyword: str, retrieved_docs: list, k: int = 10) -> float:
    """
    Normalized DCG with binary relevance.
    relevance = 1 if keyword in doc, else 0
    """

    keyword_lower = keyword.lower()
    
    # Binary relevance: 1 if keyword found, 0 otherwise
    relevances = [
        1 if keyword_lower in doc.page_content.lower() else 0
        for doc in retrieved_docs[:k]
    ]
    
    # DCG of actual ranking
    dcg = calculate_dcg(relevances, k)
    
    # Ideal DCG: best possible ranking (all 1s first)
    ideal_relevances = sorted(relevances, reverse=True)
    idcg = calculate_dcg(ideal_relevances, k)
    
    return dcg / idcg if idcg > 0 else 0.0

def evaluate_retrieval(test: TestQuestion, docs: list) -> dict:
    """
    Evaluate retrieval for one test question.
    Returns dict with MRR, nDCG, keyword coverage.
    """    
    # Calculate MRR for each keyword
    mrr_scores = [calculate_mrr(keyword, docs) for keyword in test.keywords]
    avg_mrr = sum(mrr_scores) / len(mrr_scores) if mrr_scores else 0.0
    
    # Calculate nDCG for each keyword
    ndcg_scores = [calculate_ndcg(keyword, docs) for keyword in test.keywords]
    avg_ndcg = sum(ndcg_scores) / len(ndcg_scores) if ndcg_scores else 0.0
    
    # Keyword coverage which is % of keywords found in top-k
    keywords_found = sum(1 for s in mrr_scores if s > 0)
    coverage = (keywords_found / len(test.keywords) * 100) if test.keywords else 0.0
    
    return {
        "mrr": avg_mrr,
        "ndcg": avg_ndcg,
        "keywords_found": keywords_found,
        "total_keywords": len(test.keywords),
        "keyword_coverage": coverage,
        "retrieved_docs": docs
    }

def parse_judge_reply(reply: str) -> dict:
    # Keep only the {...} part; the judge may add text or ``` around it
    start, end = reply.find("{"), reply.rfind("}")

    try:
        return json.loads(reply[start:end + 1])
    except json.JSONDecodeError:
        # A broken judge reply is not a bad answer, so don't score it 0
        return {
            "accuracy": None,
            "completeness": None,
            "relevance": None,
            "feedback": f"JUDGE ERROR, raw reply: {reply!r}"
        }

def evaluate_answer(test: TestQuestion) -> dict:
    """
    LLM-as-judge: Use Gemini to score answer quality.
    Returns scores + generated answer + retrieved docs.
    """

    # Generate answer using our RAG pipeline
    generated_answer, docs = answer_question(test.question)
    
    # Build judge prompt
    judge_prompt = f"""You are an expert evaluator assessing RAG answer quality.
Compare the generated answer to the reference answer carefully.

Question: {test.question}

Generated Answer:
{generated_answer}

Reference Answer:
{test.reference_answer}

Score each dimension from 1 (very poor) to 5 (ideal):
- accuracy: Factually correct compared to reference? (1=wrong, 5=perfect)
- completeness: All key info from reference included? (1=missing lots, 5=everything)
- relevance: Directly answers the specific question? (1=off-topic, 5=exact answer)

Respond with ONLY this JSON format, no other text:
{{"accuracy": X, "completeness": Y, "relevance": Z, "feedback": "one sentence explaining the main issue or strength"}}
"""
    
    # Call judge
    response = judge.chat.completions.create(
        model=judge_model,
        messages=[{"role": "user", "content": judge_prompt}]
    )
    
    # Parse JSON response
    result = parse_judge_reply(response.choices[0].message.content)
    
    return {
        **result,
        "generated_answer": generated_answer,
        "retrieved_docs": docs
    }


def run_cli_evaluation(test_number: int):
    """Run full evaluation for one test by index."""
    tests = load_tests()
    
    # Validate input
    if test_number < 0 or test_number >= len(tests):
        print(f"Error: test_number must be between 0 and {len(tests) - 1}")
        sys.exit(1)
    
    test = tests[test_number]
    
    # Print test info
    print(f"\n{'_'*7}")
    print(f"Test #{test_number} | Category: {test.category}")
    print(f"\n{'_'*7}")
    print(f"Question: {test.question}")
    print(f"Keywords: {', '.join(test.keywords)}")
    print(f"Reference: {test.reference_answer[:70]}...")
    
    answer = evaluate_answer(test)

    retrieval = evaluate_retrieval(test, answer["retrieved_docs"])

    # Retreival Evaluation
    print(f"\n{'_'*7}")
    print("Retrieval Metrics")
    print(f"\n{'_'*7}")

    print(f"MRR:              {retrieval['mrr']:.4f}")
    print(f"nDCG:             {retrieval['ndcg']:.4f}")
    print(f"Keywords Found:   {retrieval['keywords_found']}/{retrieval['total_keywords']}")
    print(f"Coverage:         {retrieval['keyword_coverage']:.1f}%")
    
    # Answer Evaluation
    print(f"\n{'_'*7}")
    print("Answer Metrics (LLM-as-Judge)")
    print(f"\n{'_'*7}")
    
    print(f"Accuracy:      {answer['accuracy']}/5")
    print(f"Completeness:  {answer['completeness']}/5")
    print(f"Relevance:     {answer['relevance']}/5")
    print(f"Feedback:      {answer['feedback']}")
    
    # Generated Answer
    print(f"\n{'_'*7}")
    print("Generated Answer")
    print(f"\n{'_'*7}")
    print(answer['generated_answer'])
    
    print(f"\n{'_'*7}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python eval.py <test_number>")
        sys.exit(1)
    
    try:
        test_number = int(sys.argv[1])
    except ValueError:
        print("Error: test_number must be an integer")
        sys.exit(1)
    
    run_cli_evaluation(test_number)