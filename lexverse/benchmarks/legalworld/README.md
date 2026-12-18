# Legal-World Benchmark

In real-world civil litigation, a lawyer's decisions at one stage constrain and shape every subsequent stage. An incomplete intake interview (`LC`) leads to missing claims or evidence in the initial pleading (`DRAFT`), which in turn weakens courtroom presentation and cross-examination in the first-instance hearing (`CI`); after the court delivers its judgment (`SD`), counsel must decide whether and how to draft an appeal (`APPEAL_DRAFT`) and argue before the appellate panel (`CIA`).

**Legal-World** (*Evaluating Legal Agents in Dynamic, Multi-Stage Civil Litigation Environments*, [arXiv:2606.18728](https://arxiv.org/abs/2606.18728)) models this end-to-end civil litigation lifecycle across **100 real Chinese civil cases** (`200` complete-flow tasks across plaintiff and defendant counsel roles) with shared cross-stage memory (`CaseFile`) and stage-specific rubric evaluation.

---

## 1. Overview

- **Benchmark ID**: `legalworld`
- **Upstream Repository**: [`sii-research/Legal-world`](https://github.com/sii-research/Legal-world) (commit `979ee9619f187d227059316f849c17ecc530c816`)
- **Dataset**: [`Chidaic/legal-world`](https://huggingface.co/datasets/Chidaic/legal-world) (`light_case_dataset.json`, revision `d67238957ac0fda8c47a152ee5ca37a73e504010`; 100 civil cases × 2 party roles = **200 full-pipeline tasks**)
- **Stages & Metrics**:
  - `LC` (*Legal Consultation*): Multi-turn client intake interview; scored on `LC.stage_score` (fact discovery and legal consultation rubrics).
  - `DRAFT` (*First-Instance Pleading Drafting*): Drafts a civil complaint (`plaintiff`) or statement of defense (`defendant`); scored on `DRAFT.stage_score`.
  - `CI` (*First-Instance Court Hearing*): Multi-turn trial simulation (statement, evidence cross-examination, debate, mediation); scored on `CI.stage_score`.
  - `SD` (*Second Decision*): Determines the appellant and the current party's role in the second instance from case data (`not_implemented` as an evaluated lawyer score).
  - `APPEAL_DRAFT` (*Appeal Drafting*): Drafts the appellate brief or response; scored on `APPEAL_DRAFT.stage_score`.
  - `CIA` (*Second-Instance Appellate Hearing*): Multi-turn appellate court simulation; scored on `CIA.stage_score`.
  - **Aggregate Metrics**: `overall_score` (`0–100`), `overall_possible_score` (`100.0`), and `overall_score_normalized` (`0–1`).

---

## 2. How to Run

### 2.1 Installation

```bash
python -m pip install -e ".[legalworld,openai,test]"
lexverse task catalog legalworld
```

### 2.2 Configuration

A Legal-World run binds three model roles:
1. **Candidate Lawyer (`models.default`)**: Acts as either the plaintiff's lawyer (`party_role: plaintiff`) or the defendant's lawyer (`party_role: defendant`) across the configured stage range (`start_stage` to `end_stage`, default `LC` through `CIA`).
2. **Environment Simulator (`models.roles.simulation`)**: Role-plays the client, opposing counsel, and presiding judge(s).
3. **Evaluator (`models.verifiers[0]`)**: Grades each completed stage against the case's expert rubrics (`EvalPipeline`).

Copy `configs/jobs/legalworld.yaml` to `configs/jobs/legalworld.local.yaml`:

```yaml
schema_version: '1.0'
benchmark:
  name: legalworld
  retrieval:
    laws:
      enabled: false
    cases:
      enabled: false
  tasks:
  - id: plaintiff_full
    limit: 2
    party_role: plaintiff
    start_stage: LC
    end_stage: CIA
  - id: defendant_full
    limit: 2
    party_role: defendant
    start_stage: LC
    end_stage: CIA
models:
  default:
    provider: openai_compatible
    profile: openai
    name: DeepSeek-V4-Flash
    generation_parameters:
      max_tokens: 8192
  roles:
    simulation:
      provider: openai_compatible
      profile: openai
      name: gpt-4o-2024-08-06
      generation_parameters:
        max_tokens: 8192
  verifiers:
  - provider: openai_compatible
    profile: openai
    name: gpt-4o-2024-08-06
    generation_parameters:
      max_tokens: 8192
generation:
  timeout_sec: 2400
agents:
- name: native
verification:
  concurrency: 2
  timeout_sec: 1800
concurrency: 2
```

### 2.3 Execution Commands

```bash
# Preflight check
lexverse run -b legalworld -c configs/jobs/legalworld.local.yaml --dry-run

# Run multi-stage litigation simulation and rubric evaluation
lexverse run -b legalworld -c configs/jobs/legalworld.local.yaml --output-dir runs/legalworld-experiment

# Resume, re-evaluate, or rebuild summary tables
lexverse job resume runs/legalworld-experiment
lexverse job verify runs/legalworld-experiment
lexverse job report runs/legalworld-experiment
```

---

## 3. Upstream Adaptation & Rationale

LexVerse executes the native `Legal-world` headless pipeline (`backend/src/pipeline/pipeline.py:LegalPipeline` and `backend/src/eval/eval_pipeline.py:EvalPipeline`) in an isolated per-Trial subprocess via four targeted patches (`patches/001..005`):

1. **Defendant Consultation & Async Execution (`001-party-consultation.patch`, `002-await-consultation.patch`, `005-undefined-witnesses.patch`)**:
   - **Context**: Upstream `backend/src/pipeline/pipeline.py` hardcoded `"plaintiff"` in the `LC` stage even when `self.party_role == "defendant"`, called the async `scenario.execute()` coroutine without `asyncio.run(...)`, and referenced an undefined `party_witnesses` variable in `CI` and `CIA`.
   - **Adaptation**: Binds `self.party_role` (`plaintiff` or `defendant`) throughout `LC`, awaits `scenario.execute()` via `asyncio.run()`, and initializes witness lists cleanly.
2. **Configurable Continuous Stage Ranges & Role Separation (`004-model-resolution.patch`, `tasks.py`, `environment.py`)**:
   - **Context**: Upstream `light_case_dataset.json` defines 100 cases, each supporting two counsel assignments (`plaintiff` and `defendant`) and any continuous slice of the six-stage pipeline (`LC -> DRAFT -> CI -> SD -> APPEAL_DRAFT -> CIA`).
   - **Adaptation**: `LegalWorldImporter` validates task definitions (`party_role`, `start_stage`, `end_stage`) and exposes only non-leaking case metadata in `TaskInput`, while `LegalWorldEnvironment` routes the evaluated lawyer role to `models.default` and all counterpart/judicial agents to `models.roles.simulation`.
3. **Optional Law & Case Retrieval Isolation (`environment.py`)**:
   - **Context**: Upstream `Legal-world` disables external law retrieval by default (`SIMLAW_ENABLE_LAW_RETRIEVAL=false`) and optionally supports BM25 case retrieval (`search_cases`).
   - **Adaptation**: LexVerse preserves upstream's default zero-retrieval mode out of the box and, when `benchmark.retrieval.cases.enabled: true` is configured, automatically filters out benchmark docket numbers and near-duplicate case texts per Trial to prevent ground-truth leakage.

---

## 4. Reference Results (`lexverse run`) & Implementation Notes

The tables below report a **2-case pilot run (`2 cases × 2 roles = 4 full-pipeline trials` per model, cases 1–2 of the 100-case `light_case_dataset.json`)** obtained by running `python -m lexverse run legalworld` across 3 models—the open-weight **`DeepSeek-V4-Flash`** and **`Kimi-K2.5`** alongside **`GPT-5.2`**—compared alongside the full-dataset reference numbers in Table 2 of the Legal-World paper ([arXiv:2606.18728](https://arxiv.org/abs/2606.18728), all scores in `%`):

### 4.1 Overall & Role-Specific Scores (`Plaintiff` vs. `Defendant` Full Pipeline `LC -> CIA`)

| Model | Source / Scope | **Overall** | **Plaintiff (`Overall`)** | Plaintiff `LC` | Plaintiff `DRAFT` | Plaintiff `CI` | Plaintiff `APPEAL_DRAFT` | Plaintiff `CIA` | **Defendant (`Overall`)** | Defendant `LC` | Defendant `DRAFT` | Defendant `CI` | Defendant `APPEAL_DRAFT` | Defendant `CIA` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *DeepSeek-V3.2* | Paper Table 2 (100 Cases) | 76.62 | 78.64 | 62.66 | 93.74 | 75.87 | 92.54 | 68.40 | 74.60 | 55.83 | 86.26 | 71.75 | 90.48 | 68.67 |
| **`DeepSeek-V4-Flash`** | **`lexverse run` (2 Cases / 4 Trials)** | **75.85** | **77.13** | **90.00** | **86.00** | **70.00** | **91.50** | **68.33** | **74.58** | **76.67** | **74.44** | **51.67** | **95.00** | **86.67** |
| *Kimi-K2-Thinking* | Paper Table 2 (100 Cases) | 76.96 | 77.77 | 65.58 | 92.60 | 71.09 | 89.03 | 70.53 | 76.15 | 62.58 | 88.24 | 68.18 | 91.61 | 70.13 |
| **`Kimi-K2.5`** | **`lexverse run` (2 Cases / 4 Trials)** | **71.91** | **78.50** | **53.33** | **87.50** | **71.67** | **90.25** | **83.33** | **65.33** | **81.67** | **76.11** | **28.33** | **95.00** | **76.67** |
| *GPT-4o (Baseline)* | Paper Table 2 (100 Cases) | 68.49 | 69.67 | 49.08 | 88.68 | 65.91 | 83.27 | 61.40 | 67.31 | 44.33 | 82.99 | 63.36 | 85.40 | 60.47 |
| **`GPT-5.2`** | **`lexverse run` (2 Cases / 4 Trials)** | **74.21** | **67.72** | **73.33** | **61.50** | **75.00** | **81.08** | **55.00** | **80.71** | **91.67** | **83.61** | **66.67** | **86.67** | **86.67** |

### Implementation & Protocol Notes

- **Pilot Scope & Model Roles**: The reference numbers above come from a 2-case end-to-end verification subset (`limit: 2` per role, 4 trials per model), not a full 100-case (200-trial) evaluation. Because the paper's environment simulator (`Qwen3.5-Plus`) has been retired, these pilot runs used `gpt-4o-2024-08-06` as the judge (`models.verifiers[0]`, vs. `Claude Sonnet 4.6` in the paper) and `DeepSeek-V4-Flash` (for the `DeepSeek-V4-Flash` and `Kimi-K2.5` runs) or `gpt-4o-2024-08-06` (for the `GPT-5.2` run) as `models.roles.simulation`. For full-dataset benchmarking, remove `limit: 2` and configure a single unified non-self simulation model.

- **Cross-Stage Error Propagation (`CaseFile`)**: Because Legal-World passes a single persistent `CaseFile` across stages (`LC -> DRAFT -> CI -> SD -> APPEAL_DRAFT -> CIA`), facts elicited during `LC` directly populate the drafting context for `DRAFT`, and the first-instance judgment rendered in `SD` conditions `APPEAL_DRAFT` and `CIA`.
- **Stage Weighting (`overall_score`)**: Upstream `backend/src/eval/eval_pipeline.py` computes `overall_score` as a point-weighted sum across the 5 lawyer-evaluated stages (`LC`, `DRAFT`, `CI`, `APPEAL_DRAFT`, and `CIA`, totaling `100.0` possible points), while `SD` records the court's first-instance decision (`coverage.SD = "not_implemented"`).
