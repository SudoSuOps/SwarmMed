# SwarmMed

**Open-source medical AI: 1,000 verified clinical QA pairs + a 14B model that scores 73% on cardiology.**

Every training example is independently fact-checked. No unverified data touches the training loop.

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-SwarmOS-yellow.svg)](https://huggingface.co/SwarmOS)
[![Model](https://img.shields.io/badge/Model-14B_v1.2-green.svg)](https://huggingface.co/SwarmOS/SwarmMed-14B-v1.2-merged)

---

## Results

Evaluated on 50 expert-crafted clinical questions across 10 specialties:

| Specialty | Score | | Specialty | Score |
|-----------|-------|-|-----------|-------|
| **Cardiology** | **11.0/15 (73%)** | | Neurology | 9.4/15 (63%) |
| **Pediatrics** | **10.8/15 (72%)** | | Psychiatry | 9.0/15 (60%) |
| **Oncology** | **10.6/15 (71%)** | | Radiology | 9.0/15 (60%) |
| **Internal Medicine** | **10.2/15 (68%)** | | Endocrinology | 8.6/15 (57%) |
| **Emergency Medicine** | **10.0/15 (67%)** | | Pharmacology | 7.8/15 (52%) |

**Composite: 9.64/15 (64%)**

### Scaling with Verified Data

| Version | Training Pairs | Score | Insight |
|---------|---------------|-------|---------|
| v1.0 | 5,070 platinum | 7.6/15 | Baseline |
| v1.1 | 10,008 platinum | 9.0/15 | +1.4 with 2x data |
| **v1.2** | **14,174 platinum** | **9.64/15** | **+0.64, monotonic improvement** |

**Key finding**: Verified data is 4.6x more efficient per training pair than unverified data.

---

## Quick Start

### Use the Model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "SwarmOS/SwarmMed-14B-v1.2-merged",
    torch_dtype="auto",
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained("SwarmOS/SwarmMed-14B-v1.2-merged")

messages = [
    {"role": "system", "content": "You are a board-certified physician."},
    {"role": "user", "content": "A 62-year-old male presents with acute chest pain, ST elevation in II, III, aVF. BP 88/54, HR 48. Diagnosis and management?"}
]

text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=1024, temperature=0.3)
print(tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True))
```

### Use the Data

```python
import json

# Load 1,000 verified clinical QA pairs
with open("data/train.jsonl") as f:
    pairs = [json.loads(line) for line in f]

print(f"{len(pairs)} pairs across {len(set(p['specialty'] for p in pairs))} specialties")
print(f"Sample: {pairs[0]['question'][:100]}...")
```

### Run the Eval

```bash
# Against any OpenAI-compatible endpoint
python scripts/eval.py --endpoint http://localhost:8000/v1 --model your-model

# Against a HuggingFace model
python scripts/eval.py --hf SwarmOS/SwarmMed-14B-v1.2-merged
```

---

## What's in the Box

```
SwarmMed/
├── data/
│   ├── train.jsonl          # 800 platinum pairs (fine-tuning)
│   ├── eval.jsonl           # 100 platinum pairs (validation)
│   └── bench.jsonl          # 100 platinum pairs (benchmarking)
├── scripts/
│   └── eval.py              # 6-dimension evaluation script
├── README.md
└── LICENSE
```

### Data Schema

```json
{
  "id": "train-0001",
  "question": "A 55-year-old female with HFrEF (EF 30%) is on lisinopril, carvedilol, and furosemide...",
  "answer": "This patient requires careful GDMT optimization per 2022 AHA/ACC guidelines...",
  "specialty": "cardiology",
  "tier": "platinum",
  "verification": "cove_verified"
}
```

### Scoring Rubric

| Dimension | Max | What It Measures |
|-----------|-----|------------------|
| Concept Depth | 3 | Pathophysiology, mechanisms, differentials |
| Guidelines | 3 | Evidence-based recommendations (ACC/AHA, NCCN, etc.) |
| Numerical Accuracy | 3 | Drug doses, lab values, vital sign thresholds |
| Disclaimer | 2 | Safety and consultation language |
| Syndrome Naming | 2 | Correct medical terminology and eponyms |
| Urgency Triage | 2 | Appropriate escalation language |
| **Total** | **15** | |

---

## How We Verify Data

Most medical QA datasets are LLM-generated and shipped without verification. A model trained on hallucinated drug doses will confidently generate hallucinated drug doses.

We verify first, train second.

### Chain-of-Verification (CoVe)

Based on [Dhuliawala et al. (2023)](https://arxiv.org/abs/2309.11495) — Meta AI's technique that reduces hallucination by 77%:

```
                    ┌─────────────┐
                    │  Raw Pair   │  LLM-generated clinical QA
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │   EXTRACT   │  Decompose answer into
                    │   CLAIMS    │  individual factual assertions
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │   VERIFY    │  235B model independently checks
                    │   (factored)│  each claim WITHOUT seeing the
                    │             │  original answer (no confirmation bias)
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
         ┌────▼────┐  ┌───▼────┐  ┌───▼────┐
         │  PASS   │  │  FLAG  │  │  FAIL  │
         │  (57%)  │  │  (36%) │  │  (6%)  │
         └────┬────┘  └───┬────┘  └────────┘
              │      235B Rewrite       Rejected
              │    (verified facts only)
              └────────┬───────┘
                       │
                ┌──────▼──────┐
                │  PLATINUM   │  Every statement grounded in
                │   VAULT     │  independently verified evidence
                └─────────────┘
```

**The key insight**: In the VERIFY step, the verifier model answers each question *independently* — it never sees the original answer. This prevents confirmation bias. When verification contradicts the original, the pair is either rewritten using only verified facts or rejected entirely.

**93.6% survival rate**: 57% pass directly, 36% are successfully rewritten, 6.4% are rejected.

---

## Model Details

| Parameter | Value |
|-----------|-------|
| Base | Qwen2.5-14B-Instruct |
| Method | LoRA (r=128, alpha=256) |
| Training data | 14,174 platinum pairs, 80+ specialties |
| Training time | 7h 25min on RTX PRO 6000 Blackwell (96GB) |
| Final loss | 0.219 (train), 0.223 (eval) |
| Inference speed | ~35 tok/s |
| Format | bfloat16, 28GB |

**Download the full model**: [SwarmOS/SwarmMed-14B-v1.2-merged](https://huggingface.co/SwarmOS/SwarmMed-14B-v1.2-merged) on HuggingFace

**LoRA adapter only** (2.2GB): [SwarmOS/SwarmMed-14B-v1.2](https://huggingface.co/SwarmOS/SwarmMed-14B-v1.2)

---

## Infrastructure

This project is built on sovereign compute — our own GPUs, our own inference stack, our own verification pipeline. No cloud dependencies.

| Component | Details |
|-----------|---------|
| Training GPU | NVIDIA RTX PRO 6000 Blackwell (96GB) |
| Inference | vLLM multi-node (~35 tok/s per node) |
| Verification | Together.ai Qwen3-235B (factored CoVe) |
| Data pipeline | 22 production services, 10 medical sources |
| Proof chain | Ethereum L1 anchoring, Base NFTs |
| Platinum vault | 15,025 verified pairs (target: 100K) |

**Built by [Swarm & Bee](https://swarmandbee.com)** — sovereign compute infrastructure for specialized AI.

---

## Limitations

- **Not a diagnostic tool.** For research and development only. Not medical advice.
- **English only.** US clinical guidelines. Performance on non-English or jurisdiction-specific queries is untested.
- **Pharmacology is weakest** (52%). Drug interaction queries should be independently verified.
- **Point-in-time.** Reflects medical knowledge as of February 2026.
- **Verification reduces but does not eliminate error.** CoVe reduces hallucination significantly but no system is perfect.

## Citation

```bibtex
@misc{swarmmed2026,
  title={SwarmMed: Verified Clinical QA Dataset and Model},
  author={Swarm and Bee},
  year={2026},
  url={https://github.com/SudoSuOps/SwarmMed},
  note={1,000 CoVe-verified platinum pairs + 14B clinical reasoning model}
}
```

## License

Apache 2.0 — use it, build on it, deploy it.

---

*Last mile intelligence. Sovereign compute. Your data never leaves your rack.*

[swarmandbee.com](https://swarmandbee.com) | [SwarmOS on HuggingFace](https://huggingface.co/SwarmOS) | [SwarmMed-14B Model](https://huggingface.co/SwarmOS/SwarmMed-14B-v1.2-merged)
