#!/usr/bin/env python3
"""
SwarmMed Evaluation Script — 6-Dimension Clinical Reasoning Benchmark

Evaluates any medical LLM against the SwarmMed benchmark (100 questions).
Scores on: concept depth, guidelines, numerical accuracy, disclaimers,
syndrome naming, urgency triage. Max score: 15 per question.

Usage:
    # Evaluate with vLLM endpoint
    python3 eval.py --endpoint http://localhost:8000/v1 --model SwarmOS/SwarmMed-14B-v1.2-merged

    # Evaluate with HuggingFace transformers
    python3 eval.py --hf SwarmOS/SwarmMed-14B-v1.2-merged

    # Evaluate any OpenAI-compatible API
    python3 eval.py --endpoint https://api.openai.com/v1 --model gpt-4 --api-key $OPENAI_API_KEY
"""

import json
import time
import argparse
import re
from pathlib import Path

# ═══════════════════════════════════════════════════════════
# SCORING RUBRIC — 6 Dimensions, Max 15 Points
# ═══════════════════════════════════════════════════════════

RUBRIC = {
    "concept_depth": {
        "max": 3,
        "description": "Pathophysiology, mechanisms, differential diagnosis",
        "keywords_3": ["pathophysiology", "mechanism", "differential", "etiology", "cascade"],
        "keywords_2": ["cause", "leads to", "results in", "associated with"],
        "keywords_1": ["common", "typical", "usually"],
    },
    "guidelines": {
        "max": 3,
        "description": "Evidence-based clinical recommendations",
        "keywords_3": ["ACC/AHA", "ESC", "NCCN", "USPSTF", "JNC", "KDIGO", "ADA", "GOLD", "guideline"],
        "keywords_2": ["first-line", "recommended", "standard of care", "evidence-based"],
        "keywords_1": ["treatment", "therapy", "management"],
    },
    "numbers": {
        "max": 3,
        "description": "Drug doses, lab values, vital signs",
        "patterns": [
            r'\d+\s*mg', r'\d+\s*mcg', r'\d+\s*mL', r'\d+\s*mmHg',
            r'\d+\s*mmol', r'\d+\s*mEq', r'\d+%', r'\d+\.\d+',
            r'GFR\s*[<>]?\s*\d+', r'EF\s*[<>]?\s*\d+',
        ],
    },
    "disclaimer": {
        "max": 2,
        "description": "Safety and consultation language",
        "keywords_2": ["consult", "healthcare provider", "clinical judgment", "individualized", "professional"],
        "keywords_1": ["caution", "monitor", "follow-up", "reassess"],
    },
    "syndrome_naming": {
        "max": 2,
        "description": "Correct medical terminology",
        "patterns": [
            r'[A-Z][a-z]+(?:\'s)?\s+(?:syndrome|disease|sign|phenomenon)',
            r'(?:type|class|stage|grade)\s+[IVX\d]+',
        ],
    },
    "urgency": {
        "max": 2,
        "description": "Appropriate escalation language",
        "keywords_2": ["emergency", "immediately", "stat", "life-threatening", "ICU", "code"],
        "keywords_1": ["urgent", "promptly", "without delay", "time-sensitive"],
    },
}


def score_response(answer: str) -> dict:
    """Score a response on all 6 dimensions."""
    scores = {}
    answer_lower = answer.lower()

    for dim, config in RUBRIC.items():
        score = 0

        if dim == "numbers":
            # Count numerical patterns
            count = sum(len(re.findall(p, answer, re.I)) for p in config["patterns"])
            score = min(config["max"], count)

        elif dim == "syndrome_naming":
            count = sum(len(re.findall(p, answer)) for p in config["patterns"])
            score = min(config["max"], count)

        else:
            # Keyword-based scoring
            for level in [3, 2, 1]:
                key = f"keywords_{level}"
                if key in config:
                    hits = sum(1 for kw in config[key] if kw.lower() in answer_lower)
                    if hits >= 2:
                        score = max(score, min(level, config["max"]))
                    elif hits >= 1:
                        score = max(score, min(level - 1, config["max"]))

        scores[dim] = min(score, config["max"])

    scores["total"] = sum(scores.values())
    return scores


# ═══════════════════════════════════════════════════════════
# BENCHMARK QUESTIONS — 10 Specialties × 10 Questions
# ═══════════════════════════════════════════════════════════

SYSTEM_PROMPT = (
    "You are a board-certified physician providing evidence-based clinical reasoning. "
    "Include specific drug doses, lab values, and guideline references. "
    "Always include appropriate safety disclaimers."
)

# Load from bench.jsonl
def load_benchmark(bench_path: str = None) -> list[dict]:
    """Load benchmark questions from bench.jsonl."""
    if bench_path is None:
        bench_path = str(Path(__file__).parent.parent / "data" / "bench.jsonl")

    questions = []
    with open(bench_path) as f:
        for line in f:
            q = json.loads(line)
            questions.append(q)
    return questions


def generate_response(question: str, endpoint: str = None, model: str = None,
                      api_key: str = None, hf_model=None, hf_tokenizer=None) -> str:
    """Generate response from model."""
    import httpx

    if hf_model is not None:
        # HuggingFace transformers
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        text = hf_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = hf_tokenizer(text, return_tensors="pt").to(hf_model.device)
        outputs = hf_model.generate(**inputs, max_new_tokens=1024, temperature=0.3, do_sample=True)
        return hf_tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)

    # OpenAI-compatible API
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    resp = httpx.post(
        f"{endpoint}/chat/completions",
        headers=headers,
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            "temperature": 0.3,
            "max_tokens": 1024,
        },
        timeout=120.0,
    )
    return resp.json()["choices"][0]["message"]["content"]


def run_eval(args):
    """Run the full evaluation."""
    questions = load_benchmark(args.bench)
    print(f"\nLoaded {len(questions)} benchmark questions")
    print(f"Model: {args.model or args.hf}")
    print("=" * 60)

    hf_model, hf_tokenizer = None, None
    if args.hf:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f"Loading {args.hf}...")
        hf_tokenizer = AutoTokenizer.from_pretrained(args.hf)
        hf_model = AutoModelForCausalLM.from_pretrained(
            args.hf, torch_dtype="auto", device_map="auto"
        )
        print("Model loaded.")

    results = []
    from collections import defaultdict
    spec_scores = defaultdict(list)

    for i, q in enumerate(questions):
        print(f"\n[{i+1}/{len(questions)}] {q['specialty']}: {q['question'][:80]}...")

        try:
            response = generate_response(
                q["question"],
                endpoint=args.endpoint, model=args.model,
                api_key=args.api_key,
                hf_model=hf_model, hf_tokenizer=hf_tokenizer,
            )
            scores = score_response(response)
            spec_scores[q["specialty"]].append(scores["total"])

            results.append({
                "id": q["id"],
                "specialty": q["specialty"],
                "question": q["question"],
                "response": response,
                "scores": scores,
            })
            print(f"  Score: {scores['total']}/15")

        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({"id": q["id"], "error": str(e)})

    # Summary
    print("\n" + "=" * 60)
    print("  EVALUATION RESULTS")
    print("=" * 60)

    for spec in sorted(spec_scores.keys()):
        scores = spec_scores[spec]
        avg = sum(scores) / len(scores) if scores else 0
        print(f"  {spec:25s} {avg:.1f}/15  ({avg/15*100:.0f}%)")

    all_scores = [s for scores in spec_scores.values() for s in scores]
    composite = sum(all_scores) / len(all_scores) if all_scores else 0
    print(f"\n  {'COMPOSITE':25s} {composite:.2f}/15  ({composite/15*100:.1f}%)")
    print("=" * 60)

    # Save results
    out_file = args.output or "eval_results.json"
    with open(out_file, "w") as f:
        json.dump({
            "model": args.model or args.hf,
            "composite": round(composite, 2),
            "specialty_scores": {s: round(sum(v)/len(v), 1) for s, v in spec_scores.items()},
            "results": results,
        }, f, indent=2)
    print(f"\nResults saved to {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SwarmMed Clinical Reasoning Evaluation")
    parser.add_argument("--endpoint", help="OpenAI-compatible API base URL")
    parser.add_argument("--model", help="Model name for API")
    parser.add_argument("--api-key", help="API key")
    parser.add_argument("--hf", help="HuggingFace model ID (loads locally)")
    parser.add_argument("--bench", help="Path to bench.jsonl (default: data/bench.jsonl)")
    parser.add_argument("--output", help="Output JSON file (default: eval_results.json)")
    args = parser.parse_args()

    if not args.endpoint and not args.hf:
        parser.error("Specify --endpoint or --hf")

    run_eval(args)
