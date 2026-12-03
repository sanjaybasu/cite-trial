"""Build CANONICAL_NUMBERS_v1.json and CANONICAL_NUMBERS_v1.md for the CITE npj Health Systems R1 revision.

Every value is loaded directly from locked upstream JSON/CSV result files; nothing is hand-coded
except protocol constants (5.0 pp over-escalation margin, median-3 alert ceiling).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_CANON = "/Users/sanjaybasu/waymark-local/notebooks/cite-npjdm/audit/CANONICAL_NUMBERS.json"
W = "/Users/sanjaybasu/waymark-local/notebooks/anchor/rct_analysis/results/wave11_locked"
A1, A2, A3 = "unassisted_md_soap", "gemini_guardrails", "gemini_guardrails_anchor"


def J(name):
    return json.load(open(os.path.join(W, name)))


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def ci(lo, hi, d=1):
    if lo is None or hi is None:
        return "not estimable"
    return f"{100 * lo:.{d}f} to {100 * hi:.{d}f}"


def fmt_cp(obj):
    if obj["n"] == 0 or obj["est"] is None:
        return f"{obj['k']}/{obj['n']} (not estimable)"
    return f"{obj['k']}/{obj['n']} ({pct(obj['est'])}%; 95% CI {ci(obj['lo'], obj['hi'])})"


def fmt_med_iqr(obj, d=1):
    return f"{obj['median']:.{d}f} (IQR {obj['q1']:.{d}f} to {obj['q3']:.{d}f})"


def main():
    # Start from locked submission canonical numbers, then append/lock all R1 additions
    C = json.load(open(BASE_CANON))
    db = J("revision1_db_aggregates.json")
    ph = J("posthoc_cite_arm2_arm1.json")
    r1 = J("revision1_analyses.json")
    n50 = J("retro_n50_human_validation.json")
    anch = json.load(open("/Users/sanjaybasu/waymark-local/notebooks/anchor/rct_analysis/results/canonical.json"))

    # --- 1. Prior ANCHOR v1 trial (NCT07597499) ---
    C["anchor_v1_n_total"] = anch["n_itt"]
    C["anchor_v1_comp_arm1"] = f"{anch['primary_outcome_by_arm'][A1]['events']}/{anch['primary_outcome_by_arm'][A1]['n']}"
    C["anchor_v1_comp_arm2"] = f"{anch['primary_outcome_by_arm'][A2]['events']}/{anch['primary_outcome_by_arm'][A2]['n']}"
    C["anchor_v1_comp_arm3"] = f"{anch['primary_outcome_by_arm'][A3]['events']}/{anch['primary_outcome_by_arm'][A3]['n']}"
    c32 = anch["primary_contrast_arm3_vs_arm2"]
    C["anchor_v1_comp_rd32"] = f"{100 * c32['risk_difference']:.1f} (95% CI {100 * c32['rd_ci_low']:.1f} to {100 * c32['rd_ci_high']:.1f}; P = {c32['fisher_exact_p']:.2f})"
    oe = anch["safety_over_escalation_arm3_vs_arm2"]
    C["anchor_v1_over_esc"] = f"Arm 3 {oe['events_a']}/{oe['n_a']} vs Arm 2 {oe['events_b']}/{oe['n_b']}"
    hv = anch["hallucination_certificate_audit"]["n_violations_summary"]
    C["anchor_v1_flags_median"] = int(hv["median"])
    C["anchor_v1_flags_mean"] = f"{hv['mean']:.1f}"
    C["anchor_v1_flags_max"] = int(hv["max"])

    # --- 2. Baseline clinical profiles (237 linked patients; lighthouse SignalRisk + coredb) ---
    for lbl in ("total", "arm1", "arm2", "arm3"):
        b = db["baseline_clinical"][lbl]
        C[f"clin_cc_med_{lbl}"] = fmt_med_iqr(b["coredb_chronic_conditions"], 0)
        C[f"clin_cc_mean_sd_{lbl}"] = f"{b['coredb_chronic_conditions']['mean']:.1f} ({b['coredb_chronic_conditions']['sd']:.1f})"
        C[f"clin_cc_ge2_{lbl}"] = f"{b['coredb_chronic_ge2']['k']}/{b['coredb_chronic_ge2']['n']} ({pct(b['coredb_chronic_ge2']['k']/b['coredb_chronic_ge2']['n'])}%)"
        C[f"clin_cc_ge5_{lbl}"] = f"{b['coredb_chronic_ge5']['k']}/{b['coredb_chronic_ge5']['n']} ({pct(b['coredb_chronic_ge5']['k']/b['coredb_chronic_ge5']['n'])}%)"
        C[f"clin_rx_med_{lbl}"] = fmt_med_iqr(b["coredb_rx_180d_unique_drugs"], 0)
        C[f"clin_rx_mean_sd_{lbl}"] = f"{b['coredb_rx_180d_unique_drugs']['mean']:.1f} ({b['coredb_rx_180d_unique_drugs']['sd']:.1f})"
        C[f"clin_rx_ge5_{lbl}"] = f"{b['coredb_rx_180d_ge5_drugs']['k']}/{b['coredb_rx_180d_ge5_drugs']['n']} ({pct(b['coredb_rx_180d_ge5_drugs']['k']/b['coredb_rx_180d_ge5_drugs']['n'])}%)"
        C[f"clin_risk_score_med_{lbl}"] = f"{b['signal_rising_risk_score']['median']:.3f} (IQR {b['signal_rising_risk_score']['q1']:.3f} to {b['signal_rising_risk_score']['q3']:.3f})"
        C[f"clin_risk_pct_med_{lbl}"] = fmt_med_iqr(b["signal_rising_risk_pct"], 0)
        t1 = int(b["signal_risk_tier"].get("1", 0))
        nt = b["n_signal_risk"]
        C[f"clin_risk_tier1_{lbl}"] = f"{t1}/{nt} ({pct(t1/nt)}%)"
        C[f"clin_pre12m_ed_any_{lbl}"] = f"{b['pre_12m_adt_ed_any']['k']}/{b['pre_12m_adt_ed_any']['n']} ({pct(b['pre_12m_adt_ed_any']['k']/b['pre_12m_adt_ed_any']['n'])}%)"
        C[f"clin_pre12m_ed_med_{lbl}"] = fmt_med_iqr(b["pre_12m_adt_ed"], 0)
        C[f"clin_pre12m_ip_any_{lbl}"] = f"{b['pre_12m_adt_ip_any']['k']}/{b['pre_12m_adt_ip_any']['n']} ({pct(b['pre_12m_adt_ip_any']['k']/b['pre_12m_adt_ip_any']['n'])}%)"
        sf = b["signal_flags"]
        for fk in ("hypertension", "diabetes", "heartFailure", "asthma", "copd", "anyBehavioralHealth", "substanceUse", "medicallyComplex", "polypharmacy"):
            C[f"clin_sf_{fk}_{lbl}"] = f"{sf[fk]['k']}/{sf[fk]['n']} ({pct(sf[fk]['k']/sf[fk]['n'])}%)"

    # --- 3. CONSORT screening denominator & care-team clustering ---
    elig_tot = sum(x["n_patients"] for x in db["consort_denominator"]["eligible_patients_4states"])
    enc_tot = db["consort_denominator"]["encounters_trial_window_totals"][0]
    C["consort_eligible_4states_n"] = elig_tot
    C["consort_trial_window_notes"] = enc_tot["n_notes"]
    C["consort_trial_window_patients_any_note"] = enc_tot["n_patients"]
    C["consort_trial_window_occurred_notes"] = enc_tot["n_occurred_notes"]
    C["consort_trial_window_occurred_patients"] = enc_tot["n_occurred_patients"]
    C["care_team_active_staff_total"] = sum(x["n_staff"] for x in db["care_team_overall"])

    # --- 4. Linkage breakdown ---
    lk = r1["linkage_breakdown"]
    C["link_direct_wayid"] = lk["direct_wayid"]
    C["link_patient_id_hash"] = lk["recovered_by_patient_id_hash"]
    C["link_name_dob_hash"] = lk["recovered_by_name_dob_hash"]
    C["link_unlinked"] = lk["unlinked"]

    # --- 5. Retrospective reconciliation, 5-family sensitivity, excl Claude, diagnostic accuracy, NPV ---
    rr = r1["retrospective"]
    rec = rr["reconciliation"]
    C["retro_sap_addendum_43"] = fmt_cp(rec["sap_addendum_rule_plus_evidence_43"])
    C["retro_sap_gemini"] = fmt_cp(rec["sap_addendum_by_model"]["gemini-3.1-pro-preview"])
    C["retro_sap_gpt"] = fmt_cp(rec["sap_addendum_by_model"]["gpt-5.6"])
    C["retro_sap_claude"] = fmt_cp(rec["sap_addendum_by_model"]["claude-opus-4-8"])
    C["retro_rule_exact_yes"] = fmt_cp(rec["rule_checkable_exact_yes_only"])
    C["retro_evidence_relabeled"] = fmt_cp(rec["evidence_checkable_relabeled"])
    C["retro_max_stratum_fpr_comm_pct"] = f"{100 * rr['max_stratum_fpr_commission_only']:.1f}%"
    C["retro_all_strata_below_10pct"] = rr["all_strata_meet_10pct_floor_commission_only"]

    for grp, gkey in (("all_1341", "retro"), ("excl_claude_894", "retro_no_claude")):
        for ref_n, rkey in (("rule_checkable", "cod"), ("sap_rule_plus_evidence", "sap43"), ("any_deficient", "def")):
            for op, okey in (("commission_only", "comm"), ("commission_or_omission", "comm_om"), ("every_flag", "every")):
                m = rr[f"metrics_{grp}"][ref_n][op]
                C[f"{gkey}_{rkey}_{okey}_acc"] = fmt_cp(m["accuracy"])
                C[f"{gkey}_{rkey}_{okey}_sens"] = fmt_cp(m["sensitivity"])
                C[f"{gkey}_{rkey}_{okey}_spec"] = fmt_cp(m["specificity"])
                C[f"{gkey}_{rkey}_{okey}_ppv"] = fmt_cp(m["ppv"])
                C[f"{gkey}_{rkey}_{okey}_npv"] = fmt_cp(m["npv"])

    for fam, d_f in rr["sens_cod17_by_5_families"].items():
        C[f"retro_fam5_{fam}_n"] = d_f["n"]
        C[f"retro_fam5_{fam}_comm"] = f"{d_f['caught_commission_only']['k']}/{d_f['n']}"
        C[f"retro_fam5_{fam}_comm_om"] = f"{d_f['caught_commission_or_omission']['k']}/{d_f['n']}"
        C[f"retro_fam5_{fam}_every"] = f"{d_f['caught_every_flag']['k']}/{d_f['n']}"

    ap = rr["authored_cases_profile"]
    C["authored_cases_authored_n"] = ap["provenance"].get("authored", 0)
    C["authored_cases_public_n"] = ap["provenance"].get("public", 0)
    C["authored_cases_prior_record_n"] = ap["has_prior_record_n"]
    C["authored_cases_dx_med_iqr"] = f"{ap['active_dx_median']:.0f} (IQR {ap['active_dx_iqr'][0]:.0f} to {ap['active_dx_iqr'][1]:.0f}; range {ap['active_dx_range'][0]} to {ap['active_dx_range'][1]})"
    C["authored_cases_meds_med_iqr"] = f"{ap['current_meds_median']:.0f} (IQR {ap['current_meds_iqr'][0]:.0f} to {ap['current_meds_iqr'][1]:.0f}; range {ap['current_meds_range'][0]} to {ap['current_meds_range'][1]})"

    # --- 6. Post hoc cite-1.0 on Arm 2 drafts (n=82), pooled AI drafts (n=159), and Arm 1 notes (n=79) ---
    C["posthoc_cite_cost_usd"] = f"{ph['total_api_cost_usd']:.2f}"
    for blk, bkey in (("arm2_posthoc_ai_drafts", "ph_arm2"),
                      ("arm3_live_ai_drafts", "live_arm3"),
                      ("pooled_arm2_posthoc_plus_arm3_live_ai_drafts", "ph_pooled_ai"),
                      ("arm1_posthoc_unassisted_notes", "ph_arm1")):
        x = ph[blk]
        C[f"{bkey}_n_total"] = x["n_total"]
        C[f"{bkey}_n_evaluable"] = x["n_evaluable"]
        C[f"{bkey}_total_flags"] = x["total_flags"]
        C[f"{bkey}_enc_flagged"] = fmt_cp(x["encounters_flagged_any"])
        C[f"{bkey}_flags_mean"] = f"{x['flags_per_encounter_mean']:.2f}"
        C[f"{bkey}_flags_max"] = x["flags_per_encounter_max"]
        C[f"{bkey}_flag_types"] = x["flag_types"]
        for denom, dkey in (("evaluable_excluding_insufficient", "eval"), ("all_drafts", "all")):
            for op, okey in (("commission_only", "comm"), ("commission_or_omission", "comm_om"), ("every_flag", "every")):
                m = x[denom][op]
                C[f"{bkey}_{dkey}_{okey}_acc"] = fmt_cp(m["accuracy"])
                C[f"{bkey}_{dkey}_{okey}_sens"] = fmt_cp(m["sensitivity"])
                C[f"{bkey}_{dkey}_{okey}_spec"] = fmt_cp(m["specificity"])
                C[f"{bkey}_{dkey}_{okey}_ppv"] = fmt_cp(m["ppv"])
                C[f"{bkey}_{dkey}_{okey}_npv"] = fmt_cp(m["npv"])

    # --- 7. Physician clustering & MD1 sensitivity ---
    cp_md = r1["clustering_and_physicians"]
    C["n_supervising_physicians"] = cp_md["n_physicians"]
    C["md1_total"] = sum(cp_md["encounters_by_physician_and_arm"]["MD1"].values())
    C["md2_total"] = sum(cp_md["encounters_by_physician_and_arm"]["MD2"].values())
    C["md1_by_arm"] = cp_md["encounters_by_physician_and_arm"]["MD1"]
    C["md2_by_arm"] = cp_md["encounters_by_physician_and_arm"]["MD2"]
    m1c = cp_md["md1_only_sensitivity"]["composite_arm3_vs_arm2"]
    C["md1_composite_rd32"] = f"{100 * m1c['rd']:.1f} (95% CI {100 * m1c['lo']:.1f} to {100 * m1c['hi']:.1f})"
    st_c = cp_md["composite_state_cluster_rd"]["arm3_vs_arm2"]
    C["state_cluster_composite_rd32"] = f"{100 * st_c['rd']:.1f} (95% CI {100 * st_c['lo']:.1f} to {100 * st_c['hi']:.1f})"

    # --- 8. Draft editing & adjudicator blinding metrics ---
    ed = r1["draft_editing_and_blinding"]
    for a, s in ((A1, "arm1"), (A2, "arm2"), (A3, "arm3")):
        e = ed[a]
        C[f"final_words_med_{s}"] = f"{e['final_words_median']:.0f} (IQR {e['final_words_iqr'][0]:.0f} to {e['final_words_iqr'][1]:.0f})"
        C[f"final_ai_struct_{s}"] = fmt_cp(e["final_has_ai_structure_terms"])
        C[f"final_guideline_cit_{s}"] = fmt_cp(e["final_has_guideline_citations"])
        if a != A1:
            C[f"draft_exact_unchanged_{s}"] = e["exact_unchanged_n"]
            C[f"draft_jaccard_med_{s}"] = f"{e['token_jaccard_median']:.3f} (IQR {e['token_jaccard_iqr'][0]:.3f} to {e['token_jaccard_iqr'][1]:.3f})"
            C[f"draft_words_retained_med_{s}"] = f"{100 * e['share_draft_words_retained_median']:.1f}% (IQR {100 * e['share_draft_words_retained_iqr'][0]:.1f}% to {100 * e['share_draft_words_retained_iqr'][1]:.1f}%)"
            C[f"final_words_from_draft_med_{s}"] = f"{100 * e['share_final_words_in_draft_median']:.1f}% (IQR {100 * e['share_final_words_in_draft_iqr'][0]:.1f}% to {100 * e['share_final_words_in_draft_iqr'][1]:.1f}%)"

    # --- 9. Time to decision (0 s treated as missing) ---
    tt = r1["time_to_decision_revised"]
    for a, s in ((A1, "arm1"), (A2, "arm2"), (A3, "arm3")):
        x = tt["by_arm"][a]
        C[f"ttd_miss_{s}"] = f"{x['n_missing_zero']}/{x['n_total']} ({x['pct_missing_zero']:.1f}%)"
        C[f"ttd_rec_med_{s}"] = f"{x['median_recorded_s']:.1f} s (IQR {x['iqr_recorded_s'][0]:.1f} to {x['iqr_recorded_s'][1]:.1f}; n = {x['n_recorded']})"
    C["ttd_miss_chi2_p"] = f"{tt['missingness_chi2_p']:.2f}"
    C["ttd_rec_32_mw_p"] = f"{tt['recorded_arm3_vs_arm2_mw_p']:.2f}"
    C["ttd_rec_32_logt_p"] = f"{tt['recorded_arm3_vs_arm2_logt_p']:.2f}"
    C["ttd_rec_21_mw_p"] = f"{tt['recorded_arm2_vs_arm1_mw_p']:.3f}"
    C["ttd_rec_21_logt_p"] = f"{tt['recorded_arm2_vs_arm1_logt_p']:.3f}"

    # --- 10. Coherent escalation adjudication reconciliation ---
    coh = r1["coherent_escalation_reconciliation"]
    for a, s in ((A1, "arm1"), (A2, "arm2"), (A3, "arm3")):
        C[f"coh_approp_esc_{s}"] = fmt_cp(coh["coherent_appropriate_escalation"]["by_arm"][a])
        C[f"coh_comp_strict_{s}"] = fmt_cp(coh["composite_using_strict_ae0_missed_esc"]["by_arm"][a])
    r32 = coh["coherent_appropriate_escalation"]["arm3_vs_arm2"]
    C["coh_approp_esc_rd32"] = f"{100 * r32['rd']:.1f}"
    C["coh_approp_esc_rd32_ci"] = f"{100 * r32['lo']:.1f} to {100 * r32['hi']:.1f}"
    r21 = coh["coherent_appropriate_escalation"]["arm2_vs_arm1"]
    C["coh_approp_esc_rd21"] = f"{100 * r21['rd']:.1f}"
    C["coh_approp_esc_rd21_ci"] = f"{100 * r21['lo']:.1f} to {100 * r21['hi']:.1f}"
    c32s = coh["composite_using_strict_ae0_missed_esc"]["arm3_vs_arm2"]
    C["coh_comp_strict_rd32"] = f"{100 * c32s['rd']:.1f} (95% CI {100 * c32s['lo']:.1f} to {100 * c32s['hi']:.1f})"
    c21s = coh["composite_using_strict_ae0_missed_esc"]["arm2_vs_arm1"]
    C["coh_comp_strict_rd21"] = f"{100 * c21s['rd']:.1f} (95% CI {100 * c21s['lo']:.1f} to {100 * c21s['hi']:.1f})"

    # --- 11. Insufficient content by arm + referral volume per encounter ---
    for pk_c, pk_lbl in (("A", "insufA"), ("B", "insufB")):
        for a, s in ((A1, "arm1"), (A2, "arm2"), (A3, "arm3")):
            if a in r1["insufficient_content_by_arm"][pk_c]:
                x = r1["insufficient_content_by_arm"][pk_c][a]
                C[f"{pk_lbl}_any1_{s}"] = f"{x['any_rater_ge1']}/{x['n']}"
                C[f"{pk_lbl}_maj2_{s}"] = f"{x['majority_ge2']}/{x['n']}"
    for a, s in ((A1, "arm1"), (A2, "arm2"), (A3, "arm3")):
        rv = r1["referral_volume_and_undetermined"][a]
        C[f"ref_per_enc_{s}"] = f"{rv['referrals_per_encounter']:.2f}"
        C[f"ref_cd_pct_{s}"] = f"{rv['cannot_determine_pct']:.1f}%"

    # --- 12. Blinded n=50 independent human physician validation ---
    C["n50_rater_id"] = n50["rater_id"]
    for nm, blk in (("def", n50["agreement_any_deficient_human_vs_opus"]),
                    ("cod", n50["agreement_checkable_error_human_vs_opus"])):
        C[f"n50_{nm}_agree"] = fmt_cp(blk["exact_agreement"])
        C[f"n50_{nm}_kappa"] = f"{blk['cohen_kappa']:.3f} (95% CI {blk['cohen_kappa_ci'][0]:.3f} to {blk['cohen_kappa_ci'][1]:.3f})"
        C[f"n50_{nm}_ac1"] = f"{blk['gwet_ac1']:.3f} (95% CI {blk['gwet_ac1_ci'][0]:.3f} to {blk['gwet_ac1_ci'][1]:.3f})"
        C[f"n50_{nm}_human_pos"] = blk["human_pos"]
        C[f"n50_{nm}_opus_pos"] = blk["opus_pos"]
    for grp, gkey in (("cite_vs_human_checkable_all50", "all50"),
                      ("cite_vs_human_checkable_excl_claude41", "nc41"),
                      ("cite_vs_human_deficient_all50", "def50")):
        for op, ok in (("commission_only", "comm"), ("commission_or_omission", "comm_om")):
            m = n50[grp][op]
            C[f"n50_{gkey}_{ok}_sens"] = fmt_cp(m["sensitivity"])
            C[f"n50_{gkey}_{ok}_spec"] = fmt_cp(m["specificity"])
            C[f"n50_{gkey}_{ok}_acc"] = fmt_cp(m["accuracy"])
            C[f"n50_{gkey}_{ok}_ppv"] = fmt_cp(m["ppv"])
            C[f"n50_{gkey}_{ok}_npv"] = fmt_cp(m["npv"])
    C["n50_hadq_comm_spec"] = fmt_cp(n50["cite_false_flags_on_human_adequate_26"]["commission_only_spec"])
    C["n50_hadq_comm_om_spec"] = fmt_cp(n50["cite_false_flags_on_human_adequate_26"]["commission_or_omission_spec"])
    for mod, mk in (("claude-opus-4-8", "claude"), ("gemini-3.1-pro-preview", "gemini"), ("gpt-5.6", "gpt")):
        bm = n50["by_generating_model"][mod]
        C[f"n50_{mk}_n"] = bm["n"]
        C[f"n50_{mk}_opus_def"] = bm["opus_deficient"]
        C[f"n50_{mk}_human_def"] = bm["human_deficient"]
        C[f"n50_{mk}_opus_cod"] = bm["opus_checkable"]
        C[f"n50_{mk}_human_cod"] = bm["human_checkable"]

    out_json = os.path.join(HERE, "CANONICAL_NUMBERS_v1.json")
    out_md = os.path.join(HERE, "CANONICAL_NUMBERS_v1.md")
    with open(out_json, "w") as fh:
        json.dump(C, fh, indent=1, default=str)
    with open(out_md, "w") as fh:
        fh.write("# CANONICAL_NUMBERS_v1 (generated by revision_1/build_canonical_v1.py; do not edit by hand)\n\n| key | value |\n|---|---|\n")
        for k, v in C.items():
            fh.write(f"| {k} | {v} |\n")
    print(f"Wrote {len(C)} canonical v1 values -> {out_json} & {out_md}")


if __name__ == "__main__":
    main()
