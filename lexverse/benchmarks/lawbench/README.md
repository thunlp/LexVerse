# LawBench Benchmark

To assist reliably in Chinese legal practice, a large language model must progress through three cognitive levels derived from Bloom's taxonomy: **Legal Knowledge Memorization** (recalling statutory articles and basic legal facts), **Legal Knowledge Understanding** (extracting entities, issues, marital/contractual triggers, and reading comprehension from case narratives), and **Legal Knowledge Application** (predicting charges, applicable articles, prison terms, civil damages, and consultative answers from real-world facts).

**LawBench** (*Benchmarking Legal Knowledge of Large Language Models*, [arXiv:2309.16289](https://arxiv.org/abs/2309.16289)) evaluates LLMs across **20 tasks (500 samples per task, 10,000 samples in total)** spanning these three cognitive dimensions under both zero-shot (`zero_shot`) and one-shot (`one_shot`) settings.

---

## 1. Overview

- **Benchmark ID**: `lawbench`
- **Upstream Repository**: [`open-compass/LawBench`](https://github.com/open-compass/LawBench) (commit `e30981bb3ff54c41571f222e0b23e92d27375388`)
- **Dataset**: `data/zero_shot/*.json` & `data/one_shot/*.json` (**20 tasks × 500 samples = 10,000 samples**)
- **Task Taxonomy & Metrics**:
  - **1. Legal Knowledge Memorization (`1-1` to `1-2`)**:
    - `1-1` (*Article Recitation*, ROUGE-L)
    - `1-2` (*Knowledge Question Answering*, Accuracy)
  - **2. Legal Knowledge Understanding (`2-1` to `2-10`)**:
    - `2-1` (*Document Proofread*, F0.5), `2-2` (*Dispute Focus Identification*, F1), `2-3` (*Marital Disputes Identification*, F1), `2-4` (*Issue Topic Identification*, ROUGE-L), `2-5` (*Reading Comprehension*, rc-F1), `2-6` (*Name Entity Recognition*, soft-F1), `2-7` (*Opinion Summarization*, ROUGE-L), `2-8` (*Argument Mining*, Accuracy), `2-9` (*Event Detection*, F1), `2-10` (*Trigger Word Extraction*, soft-F1)
  - **3. Legal Knowledge Application (`3-1` to `3-8`)**:
    - `3-1` (*Fact-based Article Prediction*, F1), `3-2` (*Scene-based Article Prediction*, ROUGE-L), `3-3` (*Charge Prediction*, F1), `3-4` (*Prison Term Prediction w.o Article*, Normalized Log Distance), `3-5` (*Prison Term Prediction w. Article*, Normalized Log Distance), `3-6` (*Case Analysis*, Accuracy), `3-7` (*Crimal Damages Calculation*, Accuracy), `3-8` (*Consultation*, ROUGE-L)

---

## 2. How to Run

### 2.1 Installation

```bash
python -m pip install -e ".[lawbench,openai,test]"
lexverse task catalog lawbench
```

### 2.2 Configuration

Copy `configs/jobs/lawbench.yaml` to `configs/jobs/lawbench.local.yaml`:

```yaml
schema_version: '1.0'
benchmark:
  name: lawbench
  shot: zero_shot
  tasks:
  - id: 1-1
    limit: null
  - id: 1-2
    limit: null
  - id: 2-1
    limit: null
  - id: 2-2
    limit: null
  - id: 2-3
    limit: null
  - id: 2-4
    limit: null
  - id: 2-5
    limit: null
  - id: 2-6
    limit: null
  - id: 2-7
    limit: null
  - id: 2-8
    limit: null
  - id: 2-9
    limit: null
  - id: 2-10
    limit: null
  - id: 3-1
    limit: null
  - id: 3-2
    limit: null
  - id: 3-3
    limit: null
  - id: 3-4
    limit: null
  - id: 3-5
    limit: null
  - id: 3-6
    limit: null
  - id: 3-7
    limit: null
  - id: 3-8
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
lexverse run -b lawbench -c configs/jobs/lawbench.local.yaml --dry-run

# Run full 10,000-sample evaluation
lexverse run -b lawbench -c configs/jobs/lawbench.local.yaml --output-dir runs/lawbench-qwen7b-full

# Resume, re-evaluate, or rebuild summary tables
lexverse job resume runs/lawbench-qwen7b-full
lexverse job verify runs/lawbench-qwen7b-full
lexverse job report runs/lawbench-qwen7b-full
```

### 2.4 Agent and Capability Runs

Vanilla runs require `lexverse setup`, a working Docker daemon, and an OpenAI-compatible model service that supports tool calling. Set `agents: [{name: vanilla}]` and keep the Static configuration resource-free. For a capability-augmented run, download the knowledge indexes and add them to a separate Job file:

```yaml
resources:
  knowledge:
  - collection:legal_laws
  # Optional: remove the built-in file tools; Skills then cannot be used.
  disabled_tools: [ls, read_file, write_file, edit_file, glob, grep, execute]
```

```bash
lexverse resources download indexes --collections legal_laws
lexverse run -c configs/jobs/lawbench-cap.local.yaml --output-dir runs/lawbench-vanilla-cap
```

Select collections and Skills for the experiment and check them for overlap with the evaluation data. For paired comparisons on a random sample, list the sampled IDs under each task's `cases` (see [Job configuration](../../../configs/jobs/README.md)).

---

## 3. Upstream Adaptation & Rationale

LexVerse executes the native `evaluation/evaluation_functions/*.py` modules from `open-compass/LawBench` with two targeted patches (`patches/001..002`):

1. **Lazy `rouge_chinese` Import (`001-optional-rouge-chinese.patch`)**:
   - **Context**: Upstream `evaluation/utils/function_utils.py` imports `from rouge_chinese import Rouge` at the top level even when running non-ROUGE tasks.
   - **Adaptation**: Moves the `rouge_chinese` import inside `compute_rouge(hyps, refs)` with an actionable `ImportError` message.
2. **Thread-Safe & Relocatable `wsjd.py` Execution (`002-wsjd-relocatable.patch`)**:
   - **Context**: Upstream `evaluation/evaluation_functions/wsjd.py` (`2-1` Document Proofread) calls `os.chdir('utils')`, writes fixed filenames (`tmp_pred.para`, `tmp_gold.para`) in the current directory, and shells out to `python3 parallel_to_m2.py`.
   - **Adaptation**: Resolves `evaluation/utils` relative to `__file__`, writes ChERRANT intermediate files inside an isolated `tempfile.TemporaryDirectory`, and invokes `sys.executable` with `cwd=utils_dir` without mutating the process working directory.
3. **Legacy `Qwen-7B-Chat` ChatML Stop Tokens & Middle Truncation (`lexverse/llms/local.py`)**:
   - **Context**: First-generation `Qwen-7B-Chat` uses a custom `tiktoken` vocabulary without a Jinja `chat_template`; its ChatML turn terminator `<|im_end|>` (`151645`) differs from `eos_token_id` (`<|endoftext|>` = `151643`), and a handful of long legal case documents exceed the 8,192-token context window.
   - **Adaptation**: `LocalBackend` passes `stop_token_ids=[im_end_id, im_start_id, eod_id]` to `vllm.SamplingParams` and applies head+tail middle truncation when a prompt plus `max_tokens` exceeds `context_limit`.

---

## 4. Reference Results (`lexverse run`) & Implementation Notes

The tables below report the full **10,000-sample (20 tasks × 500 samples)** zero-shot evaluation of the open-source model **`Qwen/Qwen-7B-Chat`** (run locally via `vllm` on an NVIDIA A100 GPU), alongside the reference numbers from the LawBench paper ([arXiv:2309.16289](https://arxiv.org/abs/2309.16289), all scores in `%`):

### 4.1 Category Summary (`Qwen/Qwen-7B-Chat`, Zero-Shot, 10,000 Samples)

| Model | Source | Memorization (`1-1..1-2`) | Understanding (`2-1..2-10`) | Application (`3-1..3-8`) | **Overall Average (20 Tasks)** |
| :--- | :--- | ---: | ---: | ---: | ---: |
| *GPT-4* | Paper Table 31 | 35.29 | 54.41 | 54.05 | 52.35 |
| *ChatGPT (`gpt-3.5-turbo`)* | Paper Table 31 | 25.93 | 43.31 | 44.74 | 42.15 |
| *InternLM-Chat-7B-8K* | Paper Table 31 | 27.93 | 34.19 | 39.60 | 35.73 |
| **`Qwen-7B-Chat`** | **Paper Table 31** | **26.27** | **32.66** | **45.10** | **37.00** |
| | **`lexverse run lawbench` (Full 10,000)** | **29.66** | **36.21** | **49.95** | **41.05** |

### 4.2 Per-Task Breakdown (`Qwen/Qwen-7B-Chat`, 20 Tasks × 500 Samples)

| Task ID | Task Name | Metric | Paper (`Qwen-7B-Chat`) | **`lexverse run lawbench` (500/task)** | Abstention Rate |
| :---: | :--- | :---: | ---: | ---: | ---: |
| `1-1` | Article Recitation | ROUGE-L | 18.54 | **19.93** | 0.00% |
| `1-2` | Knowledge Question Answering | Accuracy | 34.00 | **39.40** | 0.20% |
| `2-1` | Document Proofread | F0.5 | 22.56 | **16.67** | 0.00% |
| `2-2` | Dispute Focus Identification | F1 | 27.42 | **32.40** | 22.60% |
| `2-3` | Marital Disputes Identification | F1 | 31.42 | **35.38** | 11.80% |
| `2-4` | Issue Topic Identification | ROUGE-L | 35.00 | **32.00** | 14.00% |
| `2-5` | Reading Comprehension | rc-F1 | 48.48 | **48.84** | 0.00% |
| `2-6` | Name Entity Recognition | soft-F1 | 37.88 | **66.69** | 0.00% |
| `2-7` | Opinion Summarization | ROUGE-L | 36.04 | **38.28** | 0.00% |
| `2-8` | Argument Mining | Accuracy | 24.00 | **26.80** | 0.00% |
| `2-9` | Event Detection | F1 | 44.88 | **44.93** | 10.20% |
| `2-10` | Trigger Word Extraction | soft-F1 | 18.90 | **20.07** | 0.00% |
| `3-1` | Fact-based Article Prediction | F1 | 44.62 | **59.63** | 3.00% |
| `3-2` | Scene-based Article Prediction | ROUGE-L | 33.50 | **32.86** | 0.00% |
| `3-3` | Charge Prediction | F1 | 40.67 | **45.09** | 21.20% |
| `3-4` | Prison Term Prediction w.o Article | Norm. Log Dist. | 76.74 | **81.73** | 2.60% |
| `3-5` | Prison Term Prediction w. Article | Norm. Log Dist. | 77.19 | **78.92** | 4.40% |
| `3-6` | Case Analysis | Accuracy | 26.80 | **37.80** | 0.40% |
| `3-7` | Crimal Damages Calculation | Accuracy | 42.00 | **44.00** | 0.00% |
| `3-8` | Consultation | ROUGE-L | 19.32 | **19.58** | 0.00% |
| **All** | **20-Task Macro Average (10,000 Samples)** | **Mean** | **37.00** | **41.05** | **4.52%** |

### Implementation & Protocol Notes

- **Exact Evaluator Parity (`0.00` Diff on Upstream Predictions)**: Scoring the 18 public `qwen-7b-chat-hf` prediction files included in `open-compass/LawBench` (`predictions/zero_shot/qwen-7b-chat-hf/`) through `LawBenchEvaluator` reproduces the paper's published numbers to two decimal places (`0.00` discrepancy across all 18 tasks).
- **Verified Causes of Score Differences vs. Paper Table (`41.05` vs. `37.00`)**: Controlled ablations on the current HuggingFace `Qwen/Qwen-7B-Chat` checkpoint (`1-2`, `2-1`, `2-6`, `3-1`, `3-6`, 500 samples each) show that system-prompt formatting alone does **not** explain the gap (even with OpenCompass's bare prompt and `repetition_penalty=1.0`, the current checkpoint still scores `1-2=38.80`, `2-6=67.90`, `3-1=59.61`, `3-6=36.80`). Instead, three verified factors account for the differences:
  1. **Post-Publication Weight Update on `Qwen/Qwen-7B-Chat`**: LawBench's `qwen-7b-chat-hf` zero-shot predictions were committed on **2023-09-02** (testing the initial August 2023 weights), whereas Alibaba Cloud replaced the `Qwen/Qwen-7B-Chat` weights on HuggingFace on **2023-09-24** (commit `3ef28b8ce5`, *"Now we have updated both our pretrained and chat models with better performances"*), force-pushing over the earlier checkpoint history. The updated checkpoint produces newline-delimited entities in `2-6` (`464–480/500` vs. `198/500` in upstream predictions, avoiding semicolon-swallowing in `xxcq.py`) and concise answers in `1-2`/`3-6` (`11–12` multi-letter outputs vs. `110` in upstream `3-6`, avoiding `multi_choice_judge` penalties).
  2. **HuggingFace `generation_config.json` `repetition_penalty=1.1`**: Controlled ablation confirms that switching `repetition_penalty` from `1.0` to `1.1` (the default in `Qwen/Qwen-7B-Chat`'s `generation_config.json`) drops `3-1` from `59.61` to `42.72` (closely matching the paper's `44.62`) and `2-6` from `67.90` to `63.21`, whereas `vllm` with `generation_config="vllm"` uses unpenalized greedy decoding (`repetition_penalty=1.0`).
  3. **Upstream `2-1` (`wsjd.py`) `<|im_end|>` Parsing Artifact**: Upstream `qwen-7b-chat-hf/2-1.json` leaves `<|im_end|>` attached to the end of the source sentence inside `origin_prompt`; `wsjd.py` slices the source sentence with `question[start:].split('\n')[0]`, causing ChERRANT to award an extra true-positive deletion edit for `<|im_end|>` on every sample. Re-scoring upstream's exact `2-1.json` predictions after stripping `<|im_end|>` drops the upstream score from `22.56` to `12.60` (below LexVerse's `16.67`).

---

## 5. Capability Comparison (`deepseek-v4.1-flash`)

`deepseek-v4.1-flash` (`temperature: 0`, `max_tokens: 4096`, thinking disabled) is evaluated on all 10,000 items across the 20 tasks (500 items per task, zero-shot). Vanilla runs allow 8 model calls, 16 tool calls, and 300 seconds per trial, without the built-in file tools. Vanilla + capability adds the LexVerse knowledge tools (`lexverse resources download indexes`) across all tasks.

| Scenario | Overall | Δ vs Static |
| :--- | ---: | ---: |
| Static | 62.33 | +0.00 |
| Vanilla w/o capability | 63.20 | +0.87 |
| Vanilla + capability | 65.04 | +2.70 |
