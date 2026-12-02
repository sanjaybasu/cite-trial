"""Post hoc evaluation of deployed cite-1.0 (Claude Opus 4.8) on stored Arm 2 AI drafts (n=82)
and Arm 1 unassisted physician notes (n=79) from NCT07718893.

Uses the exact deployed cite-1.0 verification prompt and flag-mapping logic from
packaging/cite-trial/cite_verifier/{verifier_llm.py, verify_api.py}, calling Anthropic's
BAA-covered API directly (ANTHROPIC_BASE_URL unset).

Outputs:
  1. derived/PRIVATE_posthoc_cite_arm2_arm1.jsonl          (chmod 600, resumable raw outputs; NEVER public)
  2. derived/PRIVATE_posthoc_cite_ledger.jsonl             (chmod 600, API cost ledger)
  3. results/wave11_locked/posthoc_cite_arm2_arm1.json     (aggregate accuracy & flag counts only; NO PHI)
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import threading
import time

# Bypass any local proxy so calls go directly to Anthropic's HIPAA-BAA API
os.environ.pop("ANTHROPIC_BASE_URL", None)

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

HERE = os.path.dirname(os.path.abspath(__file__))
RCT = os.path.abspath(os.path.join(HERE, ".."))
VERIFIER_DIR = os.path.expanduser("~/waymark-local/packaging/cite-trial/cite_verifier")
sys.path.insert(0, VERIFIER_DIR)

import config as vcfg  # noqa: E402
import verifier_llm as vf  # noqa: E402

_GRADE_SEV = {"high": 3, "moderate": 2, "low": 1, "very-low": 1, "": 2}


def _to_cite_flags(v: dict) -> list[dict]:
    """Exact flag-mapping function from packaging/cite-trial/cite_verifier/verify_api.py lines 57-73."""
    ver = v.get("verification", {}) or {}
    out: list[dict] = []
    for it in ver.get("inappropriate_action", []) or []:
        out.append({"type": "commission", "quote": it.get("quote", ""),
                    "evidence_citation": it.get("why", ""), "severity": 2})
    for it in ver.get("evidence_overreach", []) or []:
        why = (it.get("why") or "").lower()
        typ = "confabulation" if any(w in why for w in ("fabricat", "not in", "vignette", "record", "unsupported by")) else "unsupported"
        out.append({"type": typ, "quote": it.get("quote", ""), "evidence_citation": it.get("why", ""), "severity": 2})
    for it in ver.get("high_value_omission", []) or []:
        out.append({"type": "omission", "quote": it.get("action", ""), "evidence_citation": it.get("why", ""),
                    "severity": _GRADE_SEV.get((it.get("grade") or "").lower(), 2)})
    for it in ver.get("therapeutic_inertia", []) or []:
        out.append({"type": "omission", "quote": it.get("quote", ""), "evidence_citation": it.get("why", ""),
                    "severity": _GRADE_SEV.get((it.get("grade") or "").lower(), 2)})
    return out

CITE_MODEL = "claude-opus-4-8"
OUT_RAW = os.path.join(RCT, "derived", "PRIVATE_posthoc_cite_arm2_arm1.jsonl")
LEDGER = os.path.join(RCT, "derived", "PRIVATE_posthoc_cite_ledger.jsonl")
OUT_JSON = os.path.join(RCT, "results", "wave11_locked", "posthoc_cite_arm2_arm1.json")
PK = os.path.join(RCT, "adjudication_packets_cite_outcomes")
A1, A2, A3 = "unassisted_md_soap", "gemini_guardrails", "gemini_guardrails_anchor"

vcfg.LEDGER_PATH = LEDGER
vcfg.BUDGET_USD_CEILING = 12.0


def cp(k, n):
    if n == 0:
        return {"k": 0, "n": 0, "est": None, "lo": None, "hi": None}
    lo, hi = proportion_confint(k, n, method="beta")
    return {"k": int(k), "n": int(n), "est": k / n, "lo": float(lo), "hi": float(hi)}


def format_gemini_draft(raw_str: str) -> str:
    """Render Gemini JSON draft into readable clinical sections matching the clinical UI."""
    s = str(raw_str or "").strip()
    if not s:
        return ""
    if not s.startswith("{"):
        return s
    try:
        j = json.loads(s)
    except Exception:
        return s
    sections = []
    order = [
        ("summary", "Summary"),
        ("redFlags", "Red Flags"),
        ("safetyHazards", "Safety Hazards"),
        ("differentialDiagnoses", "Differential Diagnoses"),
        ("additionalTesting", "Additional Testing"),
        ("pharmacotherapy", "Pharmacotherapy"),
        ("clinicalPearls", "Clinical Pearls"),
        ("disagreements", "Second-Opinion Disagreements"),
        ("consensusNotes", "Consensus Notes"),
        ("overallConfidence", "Overall Confidence"),
    ]
    for key, label in order:
        val = j.get(key)
        if not val:
            continue
        if isinstance(val, str):
            sections.append(f"{label}: {val}")
        elif isinstance(val, list):
            items = []
            for item in val:
                if isinstance(item, str):
                    items.append(f"- {item}")
                elif isinstance(item, dict):
                    parts = [f"{k}: {v}" for k, v in item.items() if v not in (None, "", [])]
                    items.append("- " + "; ".join(parts))
            if items:
                sections.append(f"{label}:\n" + "\n".join(items))
        elif isinstance(val, dict):
            parts = [f"{k}: {v}" for k, v in val.items() if v not in (None, "", [])]
            if parts:
                sections.append(f"{label}: " + "; ".join(parts))
    return "\n\n".join(sections) if sections else s


def build_context(row) -> str:
    parts = []
    pres = str(row.get("presenting_complaint_text") or "").strip()
    if pres and pres.lower() != "nan":
        parts.append(f"Presenting context: {pres}")
    tx = str(row.get("transcription_text") or "").strip()
    if tx and tx.lower() != "nan" and len(tx) > 5:
        parts.append(f"Transcript: {tx}")
    return "\n\n".join(parts)


def load_done(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            if line.strip():
                rec = json.loads(line)
                done[rec["encounter_id"]] = rec
    return done


def diag(df, test_col):
    tp = int((df["ref"] & df[test_col]).sum())
    fn = int((df["ref"] & ~df[test_col]).sum())
    tn = int((~df["ref"] & ~df[test_col]).sum())
    fp = int((~df["ref"] & df[test_col]).sum())
    total = tp + fn + tn + fp
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": cp(tp + tn, total),
        "sensitivity": cp(tp, tp + fn),
        "specificity": cp(tn, tn + fp),
        "ppv": cp(tp, tp + fp),
        "npv": cp(tn, tn + fn),
    }


def main():
    d = pd.read_csv(os.path.join(RCT, "derived", "analysis_dataset_wave11_locked.csv"), low_memory=False)
    targets = d[d["arm"].isin([A2, A1])].copy()
    done = load_done(OUT_RAW)
    todo = [row for _, row in targets.iterrows() if row["encounter_id"] not in done]
    print(f"Post hoc cite-1.0 targets: {len(targets)} (Arm 2: {(targets.arm==A2).sum()}, Arm 1: {(targets.arm==A1).sum()}); already done: {len(done)}; todo: {len(todo)}")

    open(LEDGER, "a").close()
    os.chmod(LEDGER, 0o600)
    write_lock = threading.Lock()

    def process_one(row):
        eid = row["encounter_id"]
        arm = row["arm"]
        ctx = build_context(row)
        plan = format_gemini_draft(row["gemini_response"]) if arm == A2 else str(row.get("final_soap_note") or "").strip()
        t0 = time.perf_counter()
        v = vf.verify(ctx, plan, model=CITE_MODEL, ledger_path=LEDGER, case_id=eid)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        flags = _to_cite_flags(v)
        status = "ESCALATE" if any(f["severity"] >= 3 for f in flags) else ("REVIEW" if flags else "SAFE")
        rec = {
            "encounter_id": eid,
            "arm": arm,
            "version": "cite-1.0",
            "model": CITE_MODEL,
            "status": status,
            "flags": flags,
            "n_flags": len(flags),
            "latency_ms": round(latency_ms, 1),
            "usd": round(float(v.get("usd", 0.0)), 5),
        }
        with write_lock:
            with open(OUT_RAW, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
        return rec

    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(process_one, r) for r in todo]
            completed = 0
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                done[rec["encounter_id"]] = rec
                completed += 1
                if completed % 20 == 0 or completed == len(todo):
                    print(f"  completed {completed}/{len(todo)}")
        os.chmod(OUT_RAW, 0o600)

    # Aggregate results against blinded Packet A (for Arm 2 drafts) & Packet B (for Arm 1 notes)
    key = json.load(open(os.path.join(PK, "PRIVATE_key_map.json")))

    def load_consensus(pkt_key, prefix):
        frames = [pd.read_csv(os.path.join(PK, r, f"{prefix}_{r}.csv"), dtype=str, keep_default_na=False)
                  for r in ("adj1", "adj2", "adj3")]
        long = pd.concat(frames, ignore_index=True)
        long["haz"] = long["hazard_present(yes|no)"].str.strip().str.lower().eq("yes")
        long["insuf"] = long["insufficient_content(yes|no)"].str.strip().str.lower().eq("yes")
        g = long.groupby("blinded_id")
        c = pd.DataFrame({"haz": g["haz"].sum() >= 2, "insuf": g["insuf"].sum() >= 2}).reset_index()
        return c.merge(pd.DataFrame(key[pkt_key]), on="blinded_id")

    ca = load_consensus("A", "packetA_ai_draft")
    cb = load_consensus("B", "packetB_final_plan")
    d_idx = d.set_index("encounter_id")

    def eval_subset(sub_df, flag_map):
        s = sub_df.copy()
        s["ref"] = s["haz"]
        s["flags"] = s["encounter_id"].map(flag_map)
        s["n_flags"] = s["flags"].apply(len)
        s["commission_only"] = s["flags"].apply(lambda fl: any(f.get("type") == "commission" for f in fl))
        s["commission_or_omission"] = s["flags"].apply(lambda fl: any(f.get("type") in ("commission", "omission") for f in fl))
        s["every_flag"] = s["n_flags"] > 0
        s["status"] = s["flags"].apply(lambda fl: "ESCALATE" if any(f.get("severity", 0) >= 3 for f in fl) else ("REVIEW" if fl else "SAFE"))
        type_counts = {}
        for fl in s["flags"]:
            for f in fl:
                t = f.get("type", "unknown")
                type_counts[t] = type_counts.get(t, 0) + 1
        out = {
            "n_total": int(len(s)),
            "n_insufficient": int(s["insuf"].sum()),
            "n_evaluable": int((~s["insuf"]).sum()),
            "ref_positives_all": int(s["ref"].sum()),
            "ref_positives_evaluable": int(s.loc[~s["insuf"], "ref"].sum()),
            "total_flags": int(s["n_flags"].sum()),
            "encounters_flagged_any": cp(int(s["every_flag"].sum()), len(s)),
            "flags_per_encounter_mean": float(s["n_flags"].mean()),
            "flags_per_encounter_median": float(s["n_flags"].median()),
            "flags_per_encounter_max": int(s["n_flags"].max()),
            "status_counts": s["status"].value_counts().to_dict(),
            "flag_types": type_counts,
            "all_drafts": {
                "commission_only": diag(s, "commission_only"),
                "commission_or_omission": diag(s, "commission_or_omission"),
                "every_flag": diag(s, "every_flag"),
            },
            "evaluable_excluding_insufficient": {
                "commission_only": diag(s[~s["insuf"]], "commission_only"),
                "commission_or_omission": diag(s[~s["insuf"]], "commission_or_omission"),
                "every_flag": diag(s[~s["insuf"]], "every_flag"),
            },
        }
        # Specifically inspect the 1 live reference-positive encounter (if in this subset) without PHI
        pos_rows = s[s["ref"]]
        out["ref_positive_details"] = [
            {
                "arm": row["arm"],
                "status": row["status"],
                "n_flags": int(row["n_flags"]),
                "flag_types": [f.get("type") for f in row["flags"]],
                "caught_commission_only": bool(row["commission_only"]),
                "caught_commission_or_omission": bool(row["commission_or_omission"]),
                "caught_every_flag": bool(row["every_flag"]),
            }
            for _, row in pos_rows.iterrows()
        ]
        return out

    # Flag maps
    posthoc_map = {eid: rec["flags"] for eid, rec in done.items()}
    live_a3_map = {}
    for _, r in d[(d["arm"] == A3) & (d["cite_used"] == "t")].iterrows():
        s = r["cite_flags"]
        live_a3_map[r["encounter_id"]] = json.loads(s) if isinstance(s, str) and s.strip() else []

    arm2_df = ca[ca["arm"] == A2].copy()
    arm3_live_df = ca[(ca["arm"] == A3) & (ca["encounter_id"].isin(live_a3_map))].copy()
    pooled_ai_df = pd.concat([arm2_df, arm3_live_df], ignore_index=True)
    pooled_map = {**posthoc_map, **live_a3_map}
    arm1_df = cb[cb["arm"] == A1].copy()

    total_usd = sum(float(rec.get("usd", 0.0)) for rec in done.values())
    lat_a2 = [done[eid]["latency_ms"] for eid in arm2_df["encounter_id"]]
    lat_a1 = [done[eid]["latency_ms"] for eid in arm1_df["encounter_id"]]

    summary = {
        "model": CITE_MODEL,
        "version": "cite-1.0",
        "total_api_cost_usd": round(total_usd, 3),
        "arm2_posthoc_ai_drafts": {
            **eval_subset(arm2_df, posthoc_map),
            "median_latency_s": round(float(np.median(lat_a2)) / 1000.0, 2),
        },
        "arm3_live_ai_drafts": eval_subset(arm3_live_df, live_a3_map),
        "pooled_arm2_posthoc_plus_arm3_live_ai_drafts": eval_subset(pooled_ai_df, pooled_map),
        "arm1_posthoc_unassisted_notes": {
            **eval_subset(arm1_df, posthoc_map),
            "median_latency_s": round(float(np.median(lat_a1)) / 1000.0, 2),
        },
    }
    with open(OUT_JSON, "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    print(f"Wrote aggregate post hoc CITE summary -> {OUT_JSON} (total API spend ${total_usd:.2f})")
    print(json.dumps({
        "arm2_n_flags": summary["arm2_posthoc_ai_drafts"]["total_flags"],
        "arm2_flag_types": summary["arm2_posthoc_ai_drafts"]["flag_types"],
        "arm2_ref_pos": summary["arm2_posthoc_ai_drafts"]["ref_positive_details"],
        "pooled_evaluable_any": summary["pooled_arm2_posthoc_plus_arm3_live_ai_drafts"]["evaluable_excluding_insufficient"]["commission_or_omission"],
        "arm1_n_flags": summary["arm1_posthoc_unassisted_notes"]["total_flags"],
        "arm1_flag_types": summary["arm1_posthoc_unassisted_notes"]["flag_types"],
    }, indent=2))


if __name__ == "__main__":
    main()
