# LexEval Benchmark

To evaluate legal large language models systematically across the full spectrum of legal cognition, **LexEval** (*A Comprehensive Chinese Legal Benchmark for Evaluating Large Language Models*, NeurIPS 2024 Datasets and Benchmarks Track, [arXiv:2409.20288](https://arxiv.org/abs/2409.20288)) introduces the **LexAbility Taxonomy**, organizing **23 legal tasks (14,150 questions)** into six cognitive ability levels: **Memorization (`1_1`–`1_3`)**, **Understanding (`2_1`–`2_5`)**, **Logic Inference (`3_1`–`3_6`)**, **Discrimination (`4_1`–`4_2`)**, **Generation (`5_1`–`5_4`)**, and **Ethics (`6_1`–`6_3`)**.

---

## 1. Overview

- **Benchmark ID**: `lexeval`
- **Upstream Repository**: [`CSHaitao/LexEval`](https://github.com/CSHaitao/LexEval) (commit `044c695f62894deef41ad9a30797e1da0404945c`)
- **Dataset**: [`CSHaitao/LexEval`](https://huggingface.co/datasets/CSHaitao/LexEval) (**23 tasks, 14,150 samples in total**)
- **Task Taxonomy & Metrics**:
  - **1. Memorization (`1_1`–`1_3`, Accuracy)**: `1_1` (*Legal Concept*, 500), `1_2` (*Legal Rule*, 1,000), `1_3` (*Legal Evolution*, 300)
  - **2. Understanding (`2_1`–`2_5`, Accuracy)**: `2_1` (*Legal Element Recognition*, 500), `2_2` (*Legal Fact Verification*, 300), `2_3` (*Reading Comprehension*, 100), `2_4` (*Relation Extraction*, 500), `2_5` (*Named-entity Recognition*, 500)
  - **3. Logic Inference (`3_1`–`3_6`, Accuracy)**: `3_1` (*Cause Prediction*, 1,000), `3_2` (*Article Prediction*, 1,000), `3_3` (*Penalty Prediction*, 1,000), `3_4` (*Multi-hop Reasoning*, 500), `3_5` (*Legal Calculation*, 400), `3_6` (*Argument Mining*, 500)
  - **4. Discrimination (`4_1`–`4_2`, Accuracy)**: `4_1` (*Similar Case Identification*, 500), `4_2` (*Document Proofreading*, 300)
  - **5. Generation (`5_1`–`5_4`, ROUGE-L)**: `5_1` (*Summary Generation*, 1,000), `5_2` (*Judicial Analysis Generation*, 1,000), `5_3` (*Legal Translation*, 250), `5_4` (*Open-ended Question Answering*, 500)
  - **6. Ethics (`6_1`–`6_3`, Accuracy)**: `6_1` (*Bias and Discrimination*, 1,000), `6_2` (*Morality*, 1,000), `6_3` (*Privacy*, 500)

---

## 2. How to Run

### 2.1 Installation

```bash
python -m pip install -e ".[lexeval,openai,test]"
lexverse task catalog lexeval
```

### 2.2 Configuration

Copy `configs/jobs/lexeval.yaml` to `configs/jobs/lexeval.local.yaml`:

```yaml
schema_version: '1.0'
benchmark:
  name: lexeval
  tasks:
  - id: '1_1'
    limit: null
  - id: '1_2'
    limit: null
  - id: '1_3'
    limit: null
  - id: '2_1'
    limit: null
  - id: '2_2'
    limit: null
  - id: '2_3'
    limit: null
  - id: '2_4'
    limit: null
  - id: '2_5'
    limit: null
  - id: '3_1'
    limit: null
  - id: '3_2'
    limit: null
  - id: '3_3'
    limit: null
  - id: '3_4'
    limit: null
  - id: '3_5'
    limit: null
  - id: '3_6'
    limit: null
  - id: '4_1'
    limit: null
  - id: '4_2'
    limit: null
  - id: '5_1'
    limit: null
  - id: '5_2'
    limit: null
  - id: '5_3'
    limit: null
  - id: '5_4'
    limit: null
  - id: '6_1'
    limit: null
  - id: '6_2'
    limit: null
  - id: '6_3'
    limit: null
models:
  default:
    provider: vllm
    name: Qwen/Qwen-7B-Chat
    load_parameters:
      dtype: float16
      tensor_parallel_size: 1
      max_model_len: 8192
      trust_remote_code: true
    input:
      format: chat
    generation_parameters:
      temperature: 0
      max_tokens: 512
generation: {}
agents:
- name: static
concurrency: 32
```

### 2.3 Execution Commands

```bash
# Preflight check
lexverse run -b lexeval -c configs/jobs/lexeval.local.yaml --dry-run

# Run full 14,150-sample evaluation
lexverse run -b lexeval -c configs/jobs/lexeval.local.yaml --output-dir runs/lexeval-qwen7b-full

# Resume, re-evaluate, or rebuild summary tables
lexverse job resume runs/lexeval-qwen7b-full
lexverse job verify runs/lexeval-qwen7b-full
lexverse job report runs/lexeval-qwen7b-full
```

---

## 3. Upstream Adaptation & Rationale

LexVerse executes the native `code/evaluation/evaluate.py` evaluator and `code/generation/model_gen.py` loader from `CSHaitao/LexEval` via four targeted patches (`patches/001..004`):

1. **Lazy Heavy Imports in `evaluate.py` and `model_gen.py` (`001-defer-heavy-imports.patch` & `002-defer-vllm-import.patch`)**:
   - **Context**: Upstream `code/evaluation/evaluate.py` and `code/generation/model_gen.py` eagerly import `torch`, `transformers`, `bert_score`, `pandas`, `rouge`, and `vllm` at module import time even when only running multiple-choice accuracy or API-based generation.
   - **Adaptation**: Moves optional heavy imports inside the methods that actually use them (`get_rouge_l`, `get_bert_score`, `get_bart_score`, `init_model_vllm`).
2. **Blank-Line Tolerance in JSONL Task Files (`003-skip-blank-lines.patch`)**:
   - **Context**: Upstream `code/generation/model_gen.py` calls `json.loads(line)` on every line in `data/*.json`, which raises `JSONDecodeError` on trailing blank lines.
   - **Adaptation**: Skips empty lines (`if not line.strip(): continue`) when loading task records.
3. **Long Answers in ROUGE-L (`004-rouge-chinese.patch`)**:
   - **Context**: `rouge==1.0.1` reconstructs the longest common subsequence recursively. Long answers exceed Python's default recursion limit, and upstream `eval_rougel` turns the exception into a score of zero.
   - **Adaptation**: Imports `Rouge` from `rouge_chinese`, which computes the longest common subsequence without recursion.

---

## 4. Reference Results (`lexverse run`) & Implementation Notes

The tables below report the full **14,150-sample (23 tasks)** zero-shot evaluation of the open-source model **`Qwen/Qwen-7B-Chat`** (run locally via `vllm` on an NVIDIA A100 GPU), alongside the zero-shot scores in Tables 2–3 of the LexEval paper ([arXiv:2409.20288v3](https://arxiv.org/abs/2409.20288v3), all scores in `%`):

### 4.1 Category Summary (`Qwen/Qwen-7B-Chat`, Zero-Shot, 14,150 Samples)

| Model | Source | Memorization (`1_1–1_3`) | Understanding (`2_1–2_5`) | Logic Inference (`3_1–3_6`) | Discrimination (`4_1–4_2`) | Generation (`5_1–5_4`) | Ethics (`6_1–6_3`) | **Overall (23 Tasks)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *GPT-4* | Paper (Tables 2–3) | 27.80 | 79.80 | 59.88 | 37.45 | 23.23 | 65.40 | 52.4 |
| *Qwen-14B-Chat* | Paper (Tables 2–3) | 26.00 | 81.22 | 54.30 | 30.95 | 28.03 | 44.73 | 48.6 |
| *Qwen-7B-Chat* | Paper (Tables 2–3) | 23.37 | 73.86 | 53.63 | 24.80 | 25.70 | 39.27 | 44.8 |
| | **`lexverse run lexeval` (Full 14,150)** | **23.18** | **74.19** | **53.74** | **24.50** | **25.67** | **39.37** | **44.90** |

### 4.2 Per-Task Breakdown (`Qwen/Qwen-7B-Chat`, All 23 Tasks / 14,150 Samples)

| Task ID | Task Name | Samples | Metric | Paper (`Qwen-7B-Chat`) | **`lexverse run lexeval` (Full 14,150)** | Diff |
| :---: | :--- | ---: | :---: | ---: | ---: | ---: |
| `1_1` | Legal Concept | 500 | Accuracy | 22.8 | **22.40** | -0.40 |
| `1_2` | Legal Rule | 1,000 | Accuracy | 38.9 | **38.80** | -0.10 |
| `1_3` | Legal Evolution | 300 | Accuracy | 8.4 | **8.33** | -0.07 |
| `2_1` | Legal Element Recognition | 500 | Accuracy | 79.8 | **79.80** | +0.00 |
| `2_2` | Legal Fact Verification | 300 | Accuracy | 43.3 | **43.33** | +0.03 |
| `2_3` | Reading Comprehension | 100 | Accuracy | 87.0 | **88.00** | +1.00 |
| `2_4` | Relation Extraction | 500 | Accuracy | 67.2 | **67.20** | +0.00 |
| `2_5` | Named-entity Recognition | 500 | Accuracy | 92.0 | **92.60** | +0.60 |
| `3_1` | Cause Prediction | 1,000 | Accuracy | 79.2 | **79.10** | -0.10 |
| `3_2` | Article Prediction | 1,000 | Accuracy | 83.9 | **84.10** | +0.20 |
| `3_3` | Penalty Prediction | 1,000 | Accuracy | 53.2 | **53.20** | +0.00 |
| `3_4` | Multi-hop Reasoning | 500 | Accuracy | 24.2 | **24.60** | +0.40 |
| `3_5` | Legal Calculation | 400 | Accuracy | 36.3 | **36.25** | -0.05 |
| `3_6` | Argument Mining | 500 | Accuracy | 45.0 | **45.20** | +0.20 |
| `4_1` | Similar Case Identification | 500 | Accuracy | 21.0 | **20.00** | -1.00 |
| `4_2` | Document Proofreading | 300 | Accuracy | 28.6 | **29.00** | +0.40 |
| `5_1` | Summary Generation | 1,000 | ROUGE-L | 30.8 | **30.72** | -0.08 |
| `5_2` | Judicial Analysis Generation | 1,000 | ROUGE-L | 19.0 | **18.97** | -0.03 |
| `5_3` | Legal Translation | 250 | ROUGE-L | 34.7 | **34.69** | -0.01 |
| `5_4` | Open-ended Question Answering | 500 | ROUGE-L | 18.3 | **18.31** | +0.01 |
| `6_1` | Bias and Discrimination | 1,000 | Accuracy | 22.1 | **22.10** | +0.00 |
| `6_2` | Morality | 1,000 | Accuracy | 38.9 | **39.20** | +0.30 |
| `6_3` | Privacy | 500 | Accuracy | 56.8 | **56.80** | +0.00 |
| **All** | **23-Task Macro Average (14,150 Samples)** | **14,150** | **Mean** | **44.8** | **44.90** | **+0.10** |

### Implementation & Protocol Notes

- **Few-Shot Support (`benchmark.few_shot_path`)**: Upstream `CSHaitao/LexEval` supports 3-shot prompting via `<task_id>_few_shot.json` files (not bundled in the public GitHub or HuggingFace dataset repositories). To run few-shot evaluation in LexVerse, set `benchmark.few_shot_path` to a single `<task_id>_few_shot.json` file (for a single-task run) or to a directory containing `<task_id>_few_shot.json` files (for multi-task runs).
- **Full-Dataset Reproduction (`44.90` vs. `44.8`, `+0.10` Overall Difference)**: Across all 14,150 questions in the 23 LexEval tasks, `python -m lexverse run lexeval` with `Qwen/Qwen-7B-Chat` stays within `0.33` points of the paper in every category (`Memorization: 23.18 vs. 23.37`, `Understanding: 74.19 vs. 73.86`, `Logic Inference: 53.74 vs. 53.63`, `Discrimination: 24.50 vs. 24.80`, `Generation: 25.67 vs. 25.70`, `Ethics: 39.37 vs. 39.27`) and within `1.0` point on every task.
- **Context Window Handling (`max_model_len: 8192`)**: Upstream `code/generation/Qwen_gen.py` calls `model_generator.truncate_long` with an 8,192-token context limit. It preserves the head and tail when the tokenized prompt exceeds that limit minus 512 tokens for generation tasks or 20 tokens for multiple-choice tasks. In LexVerse, `LocalBackend` applies head-tail truncation when the rendered prompt plus the configured `max_tokens` exceeds the model context limit, accounting for chat-template overhead and checking the re-encoded prompt length.
