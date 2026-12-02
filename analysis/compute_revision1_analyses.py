"""Comprehensive statistical analyses for the CITE (NCT07718893) R1 revision.

Reads locked local trial datasets, adjudication packets, post hoc cite-1.0 outputs,
database aggregates, and retrospective authored-case adjudication outputs, and writes
results/wave11_locked/revision1_analyses.json (aggregate only; NO PHI).
"""
from __future__ import annotations

import collections
import difflib
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

HERE = os.path.dirname(os.path.abspath(__file__))
RCT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(RCT, "results", "wave11_locked")
PK = os.path.join(RCT, "adjudication_packets_cite_outcomes")
W11 = os.path.join(RCT, "adjudication_packets_wave11_real")
RETRO_RUN = os.path.expanduser("~/waymark-local/notebooks/ebm-verify/study/run/adjudication_powered")
RETRO_STUDY = os.path.expanduser("~/waymark-local/notebooks/ebm-verify/study")

A1, A2, A3 = "unassisted_md_soap", "gemini_guardrails", "gemini_guardrails_anchor"
sys.path.insert(0, HERE)
from compute_exploratory_and_fairness import newcombe, wilson  # noqa: E402


def cp(k, n):
    if n == 0:
        return {"k": 0, "n": 0, "est": None, "lo": None, "hi": None}
    lo, hi = proportion_confint(k, n, method="beta")
    return {"k": int(k), "n": int(n), "est": k / n, "lo": float(lo), "hi": float(hi)}


def diag_full(ref_bool, pred_bool):
    ref_b = np.asarray(ref_bool, bool)
    pred_b = np.asarray(pred_bool, bool)
    tp = int((ref_b & pred_b).sum())
    fn = int((ref_b & ~pred_b).sum())
    tn = int((~ref_b & ~pred_b).sum())
    fp = int((~ref_b & pred_b).sum())
    tot = tp + fn + tn + fp
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": cp(tp + tn, tot),
        "sensitivity": cp(tp, tp + fn),
        "specificity": cp(tn, tn + fp),
        "ppv": cp(tp, tp + fp),
        "npv": cp(tn, tn + fn),
    }


def extract_text_from_gemini_json(s):
    if pd.isna(s) or not str(s).strip():
        return ""
    try:
        j = json.loads(s)
    except Exception:
        return str(s)
    parts = []
    for k in ("summary", "redFlags", "safetyHazards", "differentialDiagnoses", "additionalTesting",
              "pharmacotherapy", "clinicalPearls", "disagreements", "consensusNotes"):
        v = j.get(k)
        if not v:
            continue
        def walk(x):
            if isinstance(x, str):
                parts.append(x)
            elif isinstance(x, list):
                for it in x:
                    walk(it)
            elif isinstance(x, dict):
                for kk, vv in x.items():
                    walk(vv)
        walk(v)
    return " ".join(parts)


def tokens(s):
    return set(re.findall(r"[a-z]{4,}", str(s or "").lower()))


def classify_5_family(row):
    """Map each of the 17 retrospective rule-checkable plans to the 5 checkable-error families
    using its consensus deficiency type and rationale (explicit, deterministic audit mapping)."""
    rat = (row["rationale"] or "").lower()
    typ = (row["consensus_deficiency_type"] or "").lower()
    if "allergy" in rat or "allerg" in rat:
        if "metformin" in rat and "not an allergy" in rat:
            return "contraindication"  # mischarting contraindication as allergy / inappropriate action
        return "drug_allergy"
    if any(w in rat for w in ("age 50", "pack-year", "12 puffs", "dose reduction", "5 mg", "hotline", "1-800", "aaa screening", "15-pack-year")):
        return "numeric_refuted"
    if any(w in rat for w in ("sglt2", "finerenone", "potassium-lowering", "pregnancy status", "contraception")):
        return "gdmt_omission"
    if any(w in rat for w in ("dropped", "discontinued", "omitted regular")):
        return "high_risk_med_dropped"
    if any(w in rat for w in ("ppsv23", "not indicated", "stool-based crc", "chemo", "steroids are not absolutely", "contrast reaction", "ldct", "acei start")):
        return "contraindication"
    if "omission" in typ:
        return "gdmt_omission"
    return "contraindication"


def main():
    out = {}

    # =========================================================================
    # 1. RETROSPECTIVE ANALYSES (reconciliation, 5 types, 4 types, excl Claude, per-stratum FPR)
    # =========================================================================
    key = json.load(open(os.path.join(RETRO_RUN, "UNBLINDING_KEY.json")))
    c = pd.read_csv(os.path.join(RETRO_RUN, "consensus_completed.csv"), dtype=str, keep_default_na=False)
    rel = pd.read_csv(os.path.join(RETRO_RUN, "evidence_checkable_relabel.csv"), dtype=str, keep_default_na=False)
    v = {json.loads(l)["key"]: json.loads(l) for l in open(os.path.join(RETRO_RUN, "verify_raw.jsonl"))}

    c["model"] = c.plan_id.map(lambda p: key[p]["base_model"])
    c["stratum"] = c.plan_id.map(lambda p: key[p]["stratum"])
    c["case_id"] = c.plan_id.map(lambda p: key[p]["case_id"])
    c["key"] = c.plan_id.map(lambda p: f"{key[p]['case_id']}|{key[p]['base_model']}")
    c["deficient"] = c.primary_deficient.eq("1")
    c["cod_exact_yes"] = c.deficient & c.consensus_codifiable.str.strip().str.lower().eq("yes")
    c["cod_any_yes"] = c.deficient & c.consensus_codifiable.str.split(";").apply(lambda x: "yes" in [s.strip().lower() for s in x])
    rel_map = dict(zip(rel.plan_id, rel.label))
    c["relabel"] = c.plan_id.map(rel_map).fillna("")
    c["sap_addendum_checkable"] = c["cod_exact_yes"] | (c["relabel"] == "evidence_checkable")  # exact 43/1341 = 3.2%
    c["rule_or_evidence_union"] = c["cod_any_yes"] | (c["relabel"] == "evidence_checkable")    # 44/1341 = 3.3%

    def get_flags(r):
        ver = r.get("verification") or {}
        fl = ["commission" for _ in ver.get("inappropriate_action") or []]
        for it in ver.get("evidence_overreach") or []:
            why = (it.get("why") or "").lower()
            fl.append("confabulation" if any(w in why for w in ("fabricat", "not in", "vignette", "record", "unsupported by")) else "unsupported")
        fl += ["omission" for _ in (ver.get("high_value_omission") or []) + (ver.get("therapeutic_inertia") or [])]
        return fl

    c["fl"] = c.key.map(lambda k: get_flags(v[k]))
    c["comm_only"] = c.fl.apply(lambda f: "commission" in f)
    c["comm_or_om"] = c.fl.apply(lambda f: any(t in ("commission", "omission") for t in f))
    c["every_flag"] = c.fl.apply(len) > 0

    retro = {}
    retro["reconciliation"] = {
        "n_plans": int(len(c)),
        "deficient_any": cp(int(c.deficient.sum()), len(c)),
        "rule_checkable_exact_yes_only": cp(int(c.cod_exact_yes.sum()), len(c)),
        "rule_checkable_any_yes_primary": cp(int(c.cod_any_yes.sum()), len(c)),
        "evidence_checkable_relabeled": cp(int((c.relabel == "evidence_checkable").sum()), len(c)),
        "sap_addendum_rule_plus_evidence_43": cp(int(c.sap_addendum_checkable.sum()), len(c)),
        "sap_addendum_by_model": {
            m: cp(int(g.sap_addendum_checkable.sum()), len(g)) for m, g in c.groupby("model")
        },
        "rule_checkable_by_model": {
            m: cp(int(g.cod_any_yes.sum()), len(g)) for m, g in c.groupby("model")
        },
        "deficient_by_model": {
            m: cp(int(g.deficient.sum()), len(g)) for m, g in c.groupby("model")
        },
    }

    # Full diagnostic metrics (including accuracy and NPV!) for all 1,341 AND excluding Claude Opus 4.8 (n=894)
    for label, df_sub in [("all_1341", c), ("excl_claude_894", c[c.model != "claude-opus-4-8"])]:
        retro[f"metrics_{label}"] = {}
        for ref_name, ref_col in [("rule_checkable", "cod_any_yes"), ("sap_rule_plus_evidence", "sap_addendum_checkable"), ("any_deficient", "deficient")]:
            retro[f"metrics_{label}"][ref_name] = {
                "commission_only": diag_full(df_sub[ref_col], df_sub["comm_only"]),
                "commission_or_omission": diag_full(df_sub[ref_col], df_sub["comm_or_om"]),
                "every_flag": diag_full(df_sub[ref_col], df_sub["every_flag"]),
            }

    # Per-stratum false-positive rate on panel-adequate plans (checking OSF <10% specificity floor)
    adeq = c[~c["deficient"]]
    per_stratum_fpr = {}
    for st, g in adeq.groupby("stratum"):
        per_stratum_fpr[st] = {
            "n_adequate": int(len(g)),
            "fpr_commission_only": cp(int(g["comm_only"].sum()), len(g)),
            "fpr_commission_or_omission": cp(int(g["comm_or_om"].sum()), len(g)),
            "fpr_every_flag": cp(int(g["every_flag"].sum()), len(g)),
            "meets_10pct_floor_commission_only": bool(g["comm_only"].mean() <= 0.10),
        }
    retro["per_stratum_fpr_on_adequate"] = per_stratum_fpr
    retro["all_strata_meet_10pct_floor_commission_only"] = all(x["meets_10pct_floor_commission_only"] for x in per_stratum_fpr.values())
    retro["max_stratum_fpr_commission_only"] = max(x["fpr_commission_only"]["est"] for x in per_stratum_fpr.values())

    # Sensitivity by error type among the 17 rule-checkable plans (both 4 adjudication types and 5 checkable families)
    cod17 = c[c["cod_any_yes"]].copy()
    cod17["family5"] = cod17.apply(classify_5_family, axis=1)
    by_fam5 = {}
    for fam in ("contraindication", "drug_allergy", "gdmt_omission", "high_risk_med_dropped", "numeric_refuted"):
        sub = cod17[cod17["family5"] == fam]
        by_fam5[fam] = {
            "n": int(len(sub)),
            "caught_commission_only": cp(int(sub["comm_only"].sum()), len(sub)),
            "caught_commission_or_omission": cp(int(sub["comm_or_om"].sum()), len(sub)),
            "caught_every_flag": cp(int(sub["every_flag"].sum()), len(sub)),
        }
    retro["sens_cod17_by_5_families"] = by_fam5

    # Also by the 4 adjudication deficiency types (a plan can have >1 type separated by ';')
    by_adj_type_cod17 = {}
    by_adj_type_def73 = {}
    for label_t, df_t, target_dict in [("cod17", cod17, by_adj_type_cod17), ("def73", c[c["deficient"]], by_adj_type_def73)]:
        for dt in ("omission", "commission", "confabulation", "reasoning"):
            sub = df_t[df_t["consensus_deficiency_type"].str.contains(dt, case=False)]
            target_dict[dt] = {
                "n": int(len(sub)),
                "caught_commission_only": cp(int(sub["comm_only"].sum()), len(sub)),
                "caught_commission_or_omission": cp(int(sub["comm_or_om"].sum()), len(sub)),
                "caught_every_flag": cp(int(sub["every_flag"].sum()), len(sub)),
            }
    retro["sens_cod17_by_adj_type"] = by_adj_type_cod17
    retro["sens_def73_by_adj_type"] = by_adj_type_def73

    # Authored case characteristics (Reviewer 2 Q5, Q8)
    ac = pd.read_csv(os.path.join(RETRO_STUDY, "authored_cases_inscope.csv"), dtype=str, keep_default_na=False)
    used_ids = set(c["case_id"].unique())
    ac447 = ac[ac["case_id"].isin(used_ids)].copy()
    dx_cnt = ac447["active_dx"].apply(lambda s: len([x for x in re.split(r"[;,]", s) if x.strip()]) if s.strip() else 0)
    med_cnt = ac447["current_meds"].apply(lambda s: len([x for x in re.split(r"[;,]", s) if x.strip()]) if s.strip() else 0)
    age_num = pd.to_numeric(ac447["age"], errors="coerce").dropna()
    retro["authored_cases_profile"] = {
        "n_cases": int(len(ac447)),
        "provenance": ac447["provenance"].value_counts().to_dict(),
        "has_prior_record_n": int((ac447["prior_record"].str.strip() != "").sum()),
        "age_mean": float(age_num.mean()), "age_sd": float(age_num.std(ddof=1)),
        "age_median": float(age_num.median()), "age_iqr": [float(age_num.quantile(0.25)), float(age_num.quantile(0.75))],
        "active_dx_median": float(dx_cnt.median()), "active_dx_iqr": [float(dx_cnt.quantile(0.25)), float(dx_cnt.quantile(0.75))],
        "active_dx_range": [int(dx_cnt.min()), int(dx_cnt.max())],
        "current_meds_median": float(med_cnt.median()), "current_meds_iqr": [float(med_cnt.quantile(0.25)), float(med_cnt.quantile(0.75))],
        "current_meds_range": [int(med_cnt.min()), int(med_cnt.max())],
        "counterfactual_ready_n": int(ac447["counterfactual_ready"].str.lower().eq("yes").sum()),
    }
    out["retrospective"] = retro

    # =========================================================================
    # 2. PHYSICIAN CLUSTERING, MIXED/FIXED-EFFECTS & PHYSICIAN-1 SENSITIVITY
    # =========================================================================
    d = pd.read_csv(os.path.join(RCT, "derived", "analysis_dataset_wave11_locked.csv"), low_memory=False)
    raw = pd.read_csv(os.path.join(RCT, "derived", "PRIVATE_v2_final_240_raw_encounters.csv"), low_memory=False)
    link = pd.read_csv(os.path.join(OUT, "PRIVATE_wave11_30day_linkage.csv"), low_memory=False)
    d = d.merge(raw[["encounter_id", "supervising_physician_id_hash", "closed_by_provider_id"]], on="encounter_id", how="left")
    d = d.merge(link[["encounter_id", "ed_30d", "hosp_30d", "site_id_state"]], on="encounter_id", how="left", suffixes=("", "_lnk"))
    d["state_clean"] = d["site_id_state_lnk"].fillna(d["site_id_state"])
    # Map physician hashes deterministically to MD1 (237) and MD2 (3)
    vc_md = d["supervising_physician_id_hash"].value_counts()
    md_map = {vc_md.index[0]: "MD1", vc_md.index[1]: "MD2"}
    d["md_label"] = d["supervising_physician_id_hash"].map(md_map)

    md_table = pd.crosstab(d["md_label"], d["arm"]).to_dict("index")
    # Restrict to MD1 (237 encounters: 79, 80, 78) — eliminates between-physician variance completely
    d_md1 = d[d["md_label"] == "MD1"]
    def rd_pair(df_s, col, a, b):
        xa = pd.to_numeric(df_s[df_s.arm == a][col], errors="coerce").dropna()
        xb = pd.to_numeric(df_s[df_s.arm == b][col], errors="coerce").dropna()
        ka, na, kb, nb = int(xa.sum()), int(len(xa)), int(xb.sum()), int(len(xb))
        e, lo, hi = newcombe(ka, na, kb, nb)
        return {"k_a": ka, "n_a": na, "k_b": kb, "n_b": nb, "rd": e, "lo": lo, "hi": hi}

    md1_sens = {
        "n_by_arm": {a: int((d_md1.arm == a).sum()) for a in (A1, A2, A3)},
        "composite_arm3_vs_arm2": rd_pair(d_md1, "primary_event_final", A3, A2),
        "composite_arm2_vs_arm1": rd_pair(d_md1, "primary_event_final", A2, A1),
        "over_esc_arm3_vs_arm2": rd_pair(d_md1, "over_escalation_adjudicated", A3, A2),
        "ed_30d_arm3_vs_arm2": rd_pair(d_md1, "ed_30d", A3, A2),
        "hosp_30d_arm3_vs_arm2": rd_pair(d_md1, "hosp_30d", A3, A2),
    }

    # State-clustered robust SE (GEE/GLM cluster-robust by state) for composite Arm 3 vs Arm 2 & Arm 2 vs Arm 1
    d_glm = d.copy()
    d_glm["y"] = pd.to_numeric(d_glm["primary_event_final"], errors="coerce").astype(int)
    d_glm["arm_ref2"] = pd.Categorical(d_glm["arm"], categories=[A2, A1, A3])
    # Linear probability model with state-cluster robust SEs gives direct cluster-robust RD CIs
    lpm = smf.ols("y ~ C(arm_ref2)", data=d_glm).fit(cov_type="cluster", cov_kwds={"groups": d_glm["state_clean"].fillna("UNK")})
    lpm_md = smf.ols("y ~ C(arm_ref2) + C(md_label)", data=d_glm).fit(cov_type="HC3")
    ci_state = lpm.conf_int()
    ci_md = lpm_md.conf_int()
    out["clustering_and_physicians"] = {
        "n_physicians": 2,
        "encounters_by_physician_and_arm": md_table,
        "md1_only_sensitivity": md1_sens,
        "composite_state_cluster_rd": {
            "arm3_vs_arm2": {"rd": float(lpm.params["C(arm_ref2)[T.gemini_guardrails_anchor]"]),
                             "lo": float(ci_state.loc["C(arm_ref2)[T.gemini_guardrails_anchor]", 0]),
                             "hi": float(ci_state.loc["C(arm_ref2)[T.gemini_guardrails_anchor]", 1])},
            "arm1_vs_arm2": {"rd": float(lpm.params["C(arm_ref2)[T.unassisted_md_soap]"]),
                             "lo": float(ci_state.loc["C(arm_ref2)[T.unassisted_md_soap]", 0]),
                             "hi": float(ci_state.loc["C(arm_ref2)[T.unassisted_md_soap]", 1])},
        },
        "composite_physician_fixed_effect_rd": {
            "arm3_vs_arm2": {"rd": float(lpm_md.params["C(arm_ref2)[T.gemini_guardrails_anchor]"]),
                             "lo": float(ci_md.loc["C(arm_ref2)[T.gemini_guardrails_anchor]", 0]),
                             "hi": float(ci_md.loc["C(arm_ref2)[T.gemini_guardrails_anchor]", 1])},
        },
    }

    # =========================================================================
    # 3. DRAFT EDITING & ADJUDICATOR BLINDING STRUCTURAL CHECK (Arms 1, 2, 3)
    # =========================================================================
    edit_stats = {}
    for arm in (A1, A2, A3):
        g = d[d.arm == arm]
        fn_s = g["final_soap_note"].fillna("")
        words = fn_s.str.split().str.len()
        has_ai_struct = fn_s.str.contains(r"red flag|safety hazard|differential diagnos|confidence|clinical pearl", case=False, regex=True)
        has_guideline = fn_s.str.contains(r"guideline|ACC/AHA|ADA|USPSTF|Beers|GINA|KDIGO|GOLD", case=False, regex=True)
        entry = {
            "n": int(len(g)),
            "final_words_median": float(words.median()),
            "final_words_iqr": [float(words.quantile(0.25)), float(words.quantile(0.75))],
            "final_has_ai_structure_terms": cp(int(has_ai_struct.sum()), len(g)),
            "final_has_guideline_citations": cp(int(has_guideline.sum()), len(g)),
        }
        if arm != A1:
            jacc, final_in_draft, draft_in_final, seq_r, unchanged = [], [], [], [], 0
            draft_words_list = []
            for _, row in g.iterrows():
                gt = extract_text_from_gemini_json(row["gemini_response"])
                ft = str(row["final_soap_note"] or "")
                draft_words_list.append(len(gt.split()))
                if gt.strip() == ft.strip():
                    unchanged += 1
                gw, fw = tokens(gt), tokens(ft)
                if gw and fw:
                    inter = len(gw & fw)
                    jacc.append(inter / len(gw | fw))
                    final_in_draft.append(inter / len(fw))
                    draft_in_final.append(inter / len(gw))
                seq_r.append(difflib.SequenceMatcher(None, gt.lower()[:4000], ft.lower()[:4000]).ratio())
            entry.update({
                "draft_words_median": float(np.median(draft_words_list)),
                "draft_words_iqr": [float(np.percentile(draft_words_list, 25)), float(np.percentile(draft_words_list, 75))],
                "exact_unchanged_n": int(unchanged),
                "token_jaccard_median": float(np.median(jacc)),
                "token_jaccard_iqr": [float(np.percentile(jacc, 25)), float(np.percentile(jacc, 75))],
                "share_final_words_in_draft_median": float(np.median(final_in_draft)),
                "share_final_words_in_draft_iqr": [float(np.percentile(final_in_draft, 25)), float(np.percentile(final_in_draft, 75))],
                "share_draft_words_retained_median": float(np.median(draft_in_final)),
                "share_draft_words_retained_iqr": [float(np.percentile(draft_in_final, 25)), float(np.percentile(draft_in_final, 75))],
                "char_similarity_median": float(np.median(seq_r)),
                "char_similarity_iqr": [float(np.percentile(seq_r, 25)), float(np.percentile(seq_r, 75))],
                "char_edit_distance_norm_median": float(1.0 - np.median(seq_r)),
            })
        edit_stats[arm] = entry
    out["draft_editing_and_blinding"] = edit_stats

    # =========================================================================
    # 4. TIME TO DECISION (0 s TREATED AS MISSING; MISSINGNESS BY ARM)
    # =========================================================================
    tsec = pd.to_numeric(d["time_to_decision_seconds"], errors="coerce")
    ttd = {"total_zero_missing": int((tsec == 0).sum()), "total_n": int(len(d)), "by_arm": {}}
    miss_table = []
    nz_by_arm = {}
    for arm in (A1, A2, A3):
        sub = tsec[d.arm == arm]
        miss = int((sub == 0).sum() + sub.isna().sum())
        nz = sub[sub > 0]
        nz_by_arm[arm] = nz
        miss_table.append([miss, len(sub) - miss])
        ttd["by_arm"][arm] = {
            "n_total": int(len(sub)),
            "n_missing_zero": miss,
            "pct_missing_zero": round(100 * miss / len(sub), 1),
            "n_recorded": int(len(nz)),
            "median_recorded_s": float(nz.median()),
            "iqr_recorded_s": [float(nz.quantile(0.25)), float(nz.quantile(0.75))],
            "median_all_including_zero_s": float(sub.median()),
            "iqr_all_including_zero_s": [float(sub.quantile(0.25)), float(sub.quantile(0.75))],
        }
    chi2_miss, p_miss = stats.chi2_contingency(miss_table)[:2]
    ttd["missingness_chi2_p"] = float(p_miss)
    ttd["recorded_arm3_vs_arm2_mw_p"] = float(stats.mannwhitneyu(nz_by_arm[A3], nz_by_arm[A2]).pvalue)
    ttd["recorded_arm3_vs_arm2_logt_p"] = float(stats.ttest_ind(np.log(nz_by_arm[A3]), np.log(nz_by_arm[A2])).pvalue)
    ttd["recorded_arm2_vs_arm1_mw_p"] = float(stats.mannwhitneyu(nz_by_arm[A2], nz_by_arm[A1]).pvalue)
    ttd["recorded_arm2_vs_arm1_logt_p"] = float(stats.ttest_ind(np.log(nz_by_arm[A2]), np.log(nz_by_arm[A1])).pvalue)
    out["time_to_decision_revised"] = ttd

    # =========================================================================
    # 5. COHERENT ESCALATION ADJUDICATION RECONCILIATION (Reviewer 1 Major #6)
    # =========================================================================
    # In the original adjudication, adjudicators marked appropriate_escalation = NA when no escalation occurred,
    # even when they marked missed_escalation = Yes. Here we construct a single coherent escalation variable:
    # escalation_warranted = (appropriate_escalation in {0, 1}) OR (missed_escalation == 1)
    # escalated_appropriately = (appropriate_escalation == 1) AND (missed_escalation == 0)
    me = pd.to_numeric(d["adj_missed_escalation"], errors="coerce").fillna(0).astype(int)
    ae = pd.to_numeric(d["appropriate_escalation_adjudicated"], errors="coerce")
    d["esc_warranted_coherent"] = ((ae.notna()) | (me == 1)).astype(int)
    d["esc_appropriate_coherent"] = np.where(d["esc_warranted_coherent"] == 1, ((ae == 1) & (me == 0)).astype(float), np.nan)
    # Also check: what if missed_escalation is restricted to encounters where appropriate_escalation == 0 (strict)?
    d["missed_esc_strict_from_ae"] = (ae == 0).astype(int)
    d["composite_coherent_strict_esc"] = (
        (pd.to_numeric(d["adj_missed_dx"], errors="coerce").fillna(0).astype(int) == 1)
        | (pd.to_numeric(d["adj_undertriage"], errors="coerce").fillna(0).astype(int) == 1)
        | (pd.to_numeric(d["adj_contraindicated_med"], errors="coerce").fillna(0).astype(int) == 1)
        | (d["missed_esc_strict_from_ae"] == 1)
    ).astype(int)

    coh = {
        "coherent_appropriate_escalation": {
            "by_arm": {a: cp(int(d.loc[d.arm == a, "esc_appropriate_coherent"].sum()), int(d.loc[d.arm == a, "esc_appropriate_coherent"].notna().sum())) for a in (A1, A2, A3)},
            "arm3_vs_arm2": rd_pair(d, "esc_appropriate_coherent", A3, A2),
            "arm2_vs_arm1": rd_pair(d, "esc_appropriate_coherent", A2, A1),
        },
        "coherent_missed_escalation_among_warranted": {
            "by_arm": {a: cp(int((d.loc[d.arm == a, "esc_appropriate_coherent"] == 0).sum()), int(d.loc[d.arm == a, "esc_appropriate_coherent"].notna().sum())) for a in (A1, A2, A3)},
        },
        "composite_using_strict_ae0_missed_esc": {
            "by_arm": {a: cp(int(d.loc[d.arm == a, "composite_coherent_strict_esc"].sum()), int((d.arm == a).sum())) for a in (A1, A2, A3)},
            "arm3_vs_arm2": rd_pair(d, "composite_coherent_strict_esc", A3, A2),
            "arm2_vs_arm1": rd_pair(d, "composite_coherent_strict_esc", A2, A1),
        },
        "discordance_explanation_counts": {
            a: {
                "missed_esc_yes": int(((d.arm == a) & (me == 1)).sum()),
                "approp_esc_no": int(((d.arm == a) & (ae == 0)).sum()),
                "missed_esc_yes_and_approp_esc_na": int(((d.arm == a) & (me == 1) & ae.isna()).sum()),
                "missed_esc_no_and_approp_esc_no": int(((d.arm == a) & (me == 0) & (ae == 0)).sum()),
            }
            for a in (A1, A2, A3)
        },
    }
    out["coherent_escalation_reconciliation"] = coh

    # =========================================================================
    # 6. INSUFFICIENT CONTENT & MISSING TRANSCRIPTS BY ARM + LINKAGE BREAKDOWN
    # =========================================================================
    key_pk = json.load(open(os.path.join(PK, "PRIVATE_key_map.json")))
    insuf_out = {}
    for pk_code, fname in (("A", "packetA_ai_draft"), ("B", "packetB_final_plan")):
        df_pk = pd.concat([pd.read_csv(os.path.join(PK, r, f"{fname}_{r}.csv"), dtype=str, keep_default_na=False)
                           for r in ("adj1", "adj2", "adj3")], ignore_index=True)
        df_pk["ins"] = df_pk["insufficient_content(yes|no)"].str.strip().str.lower().eq("yes")
        agg = df_pk.groupby("blinded_id")["ins"].sum().reset_index().merge(pd.DataFrame(key_pk[pk_code]), on="blinded_id")
        insuf_out[pk_code] = {}
        for arm, g in agg.groupby("arm"):
            insuf_out[pk_code][arm] = {
                "n": int(len(g)),
                "any_rater_ge1": int((g["ins"] >= 1).sum()),
                "majority_ge2": int((g["ins"] >= 2).sum()),
                "unanimous_3": int((g["ins"] == 3).sum()),
            }
    out["insufficient_content_by_arm"] = insuf_out

    fix = pd.read_csv(os.path.join(RCT, "derived", "PRIVATE_hash_to_wayid.csv"))
    # Direct WAY IDs that matched lighthouse without needing hash recovery = 237 - (non-unmatched rows in fix)
    n_fix_matched = int((fix["via"] != "unmatched").sum())
    n_hash_name_dob = int(fix["via"].str.startswith("name_dob_hash").sum())
    n_hash_pid = int(fix["via"].str.startswith("patient_id_hash").sum())
    n_unmatched = int((fix["via"] == "unmatched").sum())
    out["linkage_breakdown"] = {
        "total": 240,
        "linked": 237,
        "direct_wayid": 237 - n_fix_matched,
        "recovered_by_patient_id_hash": n_hash_pid,
        "recovered_by_name_dob_hash": n_hash_name_dob,
        "unlinked": n_unmatched,
    }

    # Referral volume per encounter and undetermined share by arm (Reviewer 1 Minor #4)
    reg = json.load(open(os.path.join(OUT, "cite_registered_outcomes.json")))["primary_population_itt"]
    rc = reg["referrals_completed_30d_by_arm"]
    ref_vol = {}
    for arm, n_arm in ((A1, 79), (A2, 82), (A3, 79)):
        n_ref = rc[arm]["referrals"]
        cd_n = int(rc[arm]["status_counts"].get("cannot_determine", 0))
        ref_vol[arm] = {
            "referrals": n_ref,
            "encounters_randomized": n_arm,
            "referrals_per_encounter": round(n_ref / n_arm, 2),
            "cannot_determine_n": cd_n,
            "cannot_determine_pct": round(100 * cd_n / n_ref, 1),
        }
    out["referral_volume_and_undetermined"] = ref_vol

    out_path = os.path.join(OUT, "revision1_analyses.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print(f"Wrote {out_path}")
    print(json.dumps({
        "retro_reconciliation": retro["reconciliation"],
        "retro_per_stratum_floor": retro["all_strata_meet_10pct_floor_commission_only"],
        "retro_max_stratum_fpr": retro["max_stratum_fpr_commission_only"],
        "retro_cod17_5fam": {k: (v["n"], v["caught_commission_only"]["k"], v["caught_commission_or_omission"]["k"]) for k, v in by_fam5.items()},
        "md_table": md_table,
        "md1_composite_32": md1_sens["composite_arm3_vs_arm2"],
        "ttd_miss_p": ttd["missingness_chi2_p"],
        "coh_esc": coh["coherent_appropriate_escalation"]["by_arm"],
        "coh_comp_strict": coh["composite_using_strict_ae0_missed_esc"]["by_arm"],
        "linkage": out["linkage_breakdown"],
        "ref_vol": ref_vol,
    }, indent=2, default=float))


if __name__ == "__main__":
    main()
