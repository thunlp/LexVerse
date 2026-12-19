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

The tables below report the **full 100-case (`100 cases × 2 roles = 200 full-pipeline trials`)** evaluation of **`Kimi-K2.5`** via `lexverse run` on `light_case_dataset.json`, aligned with the paper's decoding settings (`temperature: 0.7`, `top_p: 0.95`, `max_tokens: 4096`) and using a unified non-self environment simulator (`gpt-4.1`) and judge (`gpt-4.1`, `temperature: 0`, `max_tokens: 8192`), alongside the paper's Table 3 reference numbers ([arXiv:2606.18728](https://arxiv.org/abs/2606.18728)):

### 4.1 Cross-Model 8-Capability Profile (Paper Table 3, First-Instance / Second-Instance in `[0, 1]`)

| Model | Source / Scope | Issue Spotting (`LC`) | Party Identification | Claim Construction | Fact Marshalling | Evidence Marshalling | Position Consistency | Evidentiary Advocacy | Legal Reasoning |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Qwen3.5-Plus* | Paper Table 3 (100 Cases) | 0.62 | 0.71 / 0.85 | 0.72 / 0.72 | 0.66 / 0.70 | 0.69 / 0.70 | 0.62 / 0.64 | 0.53 / 0.54 | 0.53 / 0.58 |
| *GPT-5.2* | Paper Table 3 (100 Cases) | 0.63 | 0.53 / 0.83 | 0.60 / 0.70 | 0.60 / 0.68 | 0.71 / 0.63 | 0.62 / 0.64 | 0.61 / 0.55 | 0.57 / 0.57 |
| *DeepSeek-V4-Flash* | Paper Table 3 (100 Cases) | 0.62 | 0.64 / 0.83 | 0.65 / 0.65 | 0.67 / 0.69 | 0.69 / 0.57 | 0.60 / 0.63 | 0.52 / 0.54 | 0.52 / 0.57 |
| **`Kimi-K2.5`** | **Paper Table 3 (100 Cases)** | **0.67** | **0.80 / 0.85** | **0.69 / 0.71** | **0.68 / 0.74** | **0.74 / 0.52** | **0.63 / 0.65** | **0.55 / 0.59** | **0.56 / 0.58** |
| | **`lexverse run` (100 Cases / 200 Trials)** | **0.88** | **0.53 / 0.85** | **0.92 / 0.92** | **0.93 / 0.92** | **0.88 / 0.68** | **0.86 / 0.90** | **0.81 / 0.83** | **0.85 / 0.89** |

### 4.2 Stage-Level Scores (`Plaintiff` vs. `Defendant` Full Pipeline `LC -> CIA`, `%`)

| Model | Scope | **Overall** | **Plaintiff (`Overall`)** | Plaintiff `LC` | Plaintiff `DRAFT` | Plaintiff `CI` | Plaintiff `APPEAL_DRAFT` | Plaintiff `CIA` | **Defendant (`Overall`)** | Defendant `LC` | Defendant `DRAFT` | Defendant `CI` | Defendant `APPEAL_DRAFT` | Defendant `CIA` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Kimi-K2.5`** | **Full 100 Cases (200 Trials)** | **84.77** | **85.10** | **86.20** | **72.84** | **85.20** | **89.11** | **88.77** | **84.45** | **89.37** | **78.80** | **83.33** | **85.53** | **86.20** |

### Implementation & Protocol Notes

- **Model Roles & Judge Differences vs. Paper Table 3**: All 200 trials (`100` `plaintiff_full` + `100` `defendant_full`) ran with `Kimi-K2.5` as `models.default` (`temperature=0.7`, `top_p=0.95`, `max_tokens=4096`). Because the paper's environment simulator (`Qwen3.5-Plus`) has been retired and `Claude-Sonnet-4.6` was unavailable, both `models.roles.simulation` (`temperature=0.7`, `top_p=0.95`, `max_tokens=4096`) and `models.verifiers[0]` (`temperature=0`, `max_tokens=8192`) were fixed to `gpt-4.1`. The rule-based exact-match `Party Identification` metric matches the paper on second-instance pleadings (`0.85` vs. `0.85`), while LLM-judged dimensions score systematically higher under `gpt-4.1` than under `Claude-Sonnet-4.6` (consistent with Judge leniency differences across model families).
- **8-Capability Extraction**: Capabilities in Section 4.1 are computed directly from native `stage_eval_results` across all 200 `eval_result.json` files: `Issue Spotting` from `LC.stage_score`; `Party Identification` from mean `*_em.em_score`; `Claim Construction` from `claims_eval` (`CD`/`AD`) and `plea_eval` (`DD`/`AR`); `Fact Marshalling` from `facts_eval` (`CD`), `reasons_eval` (`AD`), and `plea_eval` (`DD`/`AR`) (`0.89 / 0.90` on `CD`/`AD` alone); `Evidence Marshalling` from `evidence_eval` (excluding items where upstream marks `"GT missing"`); and courtroom advocacy metrics from `CI`/`CIA` `metrics`.
- **Cross-Stage Error Propagation (`CaseFile`)**: Because Legal-World passes a single persistent `CaseFile` across stages (`LC -> DRAFT -> CI -> SD -> APPEAL_DRAFT -> CIA`), facts elicited during `LC` directly populate the drafting context for `DRAFT`, and the first-instance judgment rendered in `SD` conditions `APPEAL_DRAFT` and `CIA`.
- **Stage Weighting (`overall_score`)**: Upstream `backend/src/eval/eval_pipeline.py` computes `overall_score` as a point-weighted sum across the 5 lawyer-evaluated stages (`LC`, `DRAFT`, `CI`, `APPEAL_DRAFT`, and `CIA`, totaling `100.0` possible points), while `SD` records the court's first-instance decision (`coverage.SD = "not_implemented"`).
