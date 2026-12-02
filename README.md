# CITE: Verifier Code, Authored Test Cases, and Trial Analysis Scripts

Code and non-patient retrospective materials for *"Retrospective testing and randomized feasibility evaluation of guardrails and a verifier for AI care plans"* (Under review, 2026; ClinicalTrials.gov NCT07718893; analysis plan posted at https://osf.io/vb5f3 on 13 July 2026, before first enrollment).

**Archival DOI (Zenodo v1.1.1):** https://doi.org/10.5281/zenodo.24763865 (all versions: https://doi.org/10.5281/zenodo.24762742)

This repository contains **no patient-level data, clinical notes, patient identifiers, or randomization keys**. Live trial individual participant data derive from Medicaid records and cannot be shared publicly under federal and state privacy restrictions; aggregate trial results are submitted to ClinicalTrials.gov (NCT07718893).

## Contents

| Folder / File | What it holds |
|---|---|
| `cite_verifier/` | Deployed CITE verifier (`cite-1.0`): the five files packaged in the trial service. `verify_api.py` defines the REST API and maps verifier detections to typed flags and severity banners; `verifier_llm.py` holds the fixed verification prompt sent to Claude Opus 4.8. CITE does not retrieve guideline text at run time. |
| `retrospective_data/` | All 447 synthetic and adapted public Medicaid test cases (`authored_cases_447.csv`, zero patient records), the adjudication rubric (`adjudication_rubric.md`), all 1,341 retrospective model care plans (`retrospective_plans_1341.jsonl`), the 1,341 consensus ratings (`retrospective_consensus_1341.csv`), and the blinded 50-plan cross-vendor sensitivity audit (`retro_n50_crossvendor_gpt6_ratings.csv` and `retro_n50_crossvendor_gpt6_summary.json`; OpenAI GPT-6 cross-vendor model check, not human physician adjudication). |
| `analysis/` | Analysis scripts for the registered, protocol-specified, exploratory, post hoc Arm 2/Arm 1 verifier, and blinded 50-plan cross-vendor sensitivity evaluations (`analyze_retro_n50_crossvendor.py`), adjudication packet builders, 30-day ADT/claims linkage, and ClinicalTrials.gov results tables. |
| `reported_numbers/` | Canonical numeric lock (`CANONICAL_NUMBERS_v1.json` and `.md`), de-identified 11-flag aggregate trial table (`trial_flag_level_aggregate.csv`), canonical builder (`build_canonical_v1.py`), and data-driven figure generator (`make_figures_v1.py`). |
| `CITATION.cff` | Citation metadata prepared for Zenodo archival DOI release. |

## Running the code

Trial-level analysis scripts expect the authors' local directory layout for protected Medicaid trial files that are not distributed. Database queries use an internal read-only helper (`wm_conn`) with just-in-time Vault credentials; neither is included. The verifier requires an Anthropic API key in the environment (`CITE_MODEL` defaults to `claude-opus-4-8`); setting `CITE_MOCK=1` returns the response schema without making an API call.
