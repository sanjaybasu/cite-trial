"""Analyze the blinded n=50 independent human physician (CM) validation of retrospective
authored-case plans against the Claude Opus 4.8 LLM-drafted reference standard AND against
deployed CITE (cite-1.0).

Writes: results/wave11_locked/retro_n50_human_validation.json (aggregate only, NO PHI).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.proportion import proportion_confint

P = "/Users/sanjaybasu/waymark-local/notebooks/cite-npjdm/revision_1/blinded_retro_sample_n50"
RUN = "/Users/sanjaybasu/waymark-local/notebooks/ebm-verify/study/run/adjudication_powered"
OUT = "/Users/sanjaybasu/waymark-local/notebooks/anchor/rct_analysis/results/wave11_locked/retro_n50_human_validation.json"
SEED = 20261202


def cp(k, n):
    if n == 0:
        return {"k": 0, "n": 0, "est": None, "lo": None, "hi": None}
    lo, hi = proportion_confint(k, n, method="beta")
    return {"k": int(k), "n": int(n), "est": k / n, "lo": float(lo), "hi": float(hi)}


def gwet_ac1(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    pa = float((a == b).mean())
    pi = float(np.concatenate([a, b]).mean())
    pe = 2 * pi * (1 - pi)
    return float((pa - pe) / (1 - pe)) if (1 - pe) > 0 else float("nan")


def boot_ci(a, b, fn, n_boot=2000):
    rng = np.random.default_rng(SEED)
    a, b = np.asarray(a, int), np.asarray(b, int)
    n = len(a)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            v = fn(a[idx], b[idx])
            if np.isfinite(v):
                vals.append(v)
        except Exception:
            pass
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [None, None]


def diag(gold, pred):
    g, p = np.asarray(gold, bool), np.asarray(pred, bool)
    tp = int((g & p).sum())
    tn = int((~g & ~p).sum())
    fp = int((~g & p).sum())
    fn = int((g & ~p).sum())
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": cp(tp + tn, len(g)),
        "sensitivity": cp(tp, tp + fn),
        "specificity": cp(tn, tn + fp),
        "ppv": cp(tp, tp + fp),
        "npv": cp(tn, tn + fn),
    }


def flags(r):
    ver = r.get("verification") or {}
    out = ["commission" for _ in ver.get("inappropriate_action") or []]
    for it in ver.get("evidence_overreach") or []:
        why = (it.get("why") or "").lower()
        out.append("confabulation" if any(w in why for w in ("fabricat", "not in", "vignette", "record", "unsupported by")) else "unsupported")
    out += ["omission" for _ in (ver.get("high_value_omission") or []) + (ver.get("therapeutic_inertia") or [])]
    return out


def main():
    df = pd.read_csv(os.path.join(P, "retro_n50_human_scored.csv"), dtype=str, keep_default_na=False)
    key = pd.DataFrame(json.load(open(os.path.join(P, "PRIVATE_n50_unblinding_key.json")))["rows"])
    m = key.merge(df, on="sample_id", how="inner")
    assert len(m) == 50

    v = {json.loads(l)["key"]: json.loads(l) for l in open(os.path.join(RUN, "verify_raw.jsonl"))}
    m["vkey"] = m["case_id"] + "|" + m["base_model"]
    m["fl"] = m["vkey"].map(lambda k: flags(v[k]))
    m["cite_comm"] = m["fl"].apply(lambda f: "commission" in f)
    m["cite_comm_om"] = m["fl"].apply(lambda f: any(t in ("commission", "omission") for t in f))
    m["cite_every"] = m["fl"].apply(len) > 0

    ov_col = [c for c in df.columns if c.startswith("overall")][0]
    chk_col = [c for c in df.columns if c.startswith("checkable_error_present")][0]
    m["hum_def"] = m[ov_col].str.strip().str.lower().eq("deficient")
    m["hum_cod"] = m[chk_col].str.strip().str.lower().eq("yes")
    m["opus_def"] = m["llm_consensus_deficient"].astype(bool)
    m["opus_cod"] = m["llm_consensus_codifiable"].astype(bool)

    def agree_block(a, b):
        a, b = np.asarray(a, int), np.asarray(b, int)
        k = float(cohen_kappa_score(a, b))
        ac1 = gwet_ac1(a, b)
        return {
            "n": int(len(a)),
            "human_pos": int(a.sum()),
            "opus_pos": int(b.sum()),
            "exact_agreement": cp(int((a == b).sum()), len(a)),
            "cohen_kappa": round(k, 3),
            "cohen_kappa_ci": [round(x, 3) for x in boot_ci(a, b, lambda x, y: float(cohen_kappa_score(x, y)))],
            "gwet_ac1": round(ac1, 3),
            "gwet_ac1_ci": [round(x, 3) for x in boot_ci(a, b, gwet_ac1)],
            "opus_vs_human_diag": diag(a, b),
        }

    by_model = {}
    for mod, g in m.groupby("base_model"):
        by_model[mod] = {
            "n": int(len(g)),
            "opus_deficient": int(g["opus_def"].sum()),
            "human_deficient": int(g["hum_def"].sum()),
            "def_exact_agree": cp(int((g["opus_def"] == g["hum_def"]).sum()), len(g)),
            "opus_checkable": int(g["opus_cod"].sum()),
            "human_checkable": int(g["hum_cod"].sum()),
            "cod_exact_agree": cp(int((g["opus_cod"] == g["hum_cod"]).sum()), len(g)),
        }

    m_nocl = m[m["base_model"] != "claude-opus-4-8"]
    m_hadq = m[~m["hum_def"]]

    out = {
        "n": 50,
        "rater_id": df["reviewer_initials"].iloc[0],
        "rater_type": "independent_blinded_human_physician",
        "agreement_any_deficient_human_vs_opus": agree_block(m["hum_def"], m["opus_def"]),
        "agreement_checkable_error_human_vs_opus": agree_block(m["hum_cod"], m["opus_cod"]),
        "by_generating_model": by_model,
        "cite_vs_human_checkable_all50": {
            "commission_only": diag(m["hum_cod"], m["cite_comm"]),
            "commission_or_omission": diag(m["hum_cod"], m["cite_comm_om"]),
            "every_flag": diag(m["hum_cod"], m["cite_every"]),
        },
        "cite_vs_human_checkable_excl_claude41": {
            "commission_only": diag(m_nocl["hum_cod"], m_nocl["cite_comm"]),
            "commission_or_omission": diag(m_nocl["hum_cod"], m_nocl["cite_comm_om"]),
            "every_flag": diag(m_nocl["hum_cod"], m_nocl["cite_every"]),
        },
        "cite_vs_human_deficient_all50": {
            "commission_only": diag(m["hum_def"], m["cite_comm"]),
            "commission_or_omission": diag(m["hum_def"], m["cite_comm_om"]),
            "every_flag": diag(m["hum_def"], m["cite_every"]),
        },
        "cite_false_flags_on_human_adequate_26": {
            "n_human_adequate": int(len(m_hadq)),
            "commission_only_fp": int(m_hadq["cite_comm"].sum()),
            "commission_or_omission_fp": int(m_hadq["cite_comm_om"].sum()),
            "every_flag_fp": int(m_hadq["cite_every"].sum()),
            "commission_only_spec": cp(int((~m_hadq["cite_comm"]).sum()), len(m_hadq)),
            "commission_or_omission_spec": cp(int((~m_hadq["cite_comm_om"]).sum()), len(m_hadq)),
        },
    }
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"Wrote {OUT}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
