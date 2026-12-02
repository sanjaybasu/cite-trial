"""Figures for the CITE npj Health Systems R1 revision.

Every plotted value is read directly from revision_1/CANONICAL_NUMBERS_v1.json (and locked
analysis_dataset_wave11_locked.csv for the exact Arm 3 flag-count histogram in Fig. 2b).
Writes revision_1/figures/Fig{1,2,3}.{png,pdf}.
"""
from __future__ import annotations

import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from statsmodels.stats.proportion import proportion_confint  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
DATA = "/Users/sanjaybasu/waymark-local/notebooks/anchor/rct_analysis/derived/analysis_dataset_wave11_locked.csv"
C = json.load(open(os.path.join(HERE, "CANONICAL_NUMBERS_v1.json")))

BLUE, ORANGE, AQUA, GRAY, INK, INK2, SURF = "#2a78d6", "#d95f02", "#1b9e77", "#6e6d68", "#111111", "#4a4946", "#ffffff"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": SURF,
    "axes.facecolor": SURF,
    "savefig.facecolor": SURF,
    "axes.linewidth": 0.9,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
})


def kn(s):
    k, n = re.match(r"(\d+)/(\d+)", str(s)).groups()
    return int(k), int(n)


def rng(s):
    a, b = [float(x) for x in re.findall(r"-?\d+\.\d+", str(s))]
    return a, b


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def tbox(ax, x, y, text, fc="#f4f3ef", fs=6.7, weight="normal", ec=INK2):
    ax.text(
        x, y, text, ha="center", va="center", fontsize=fs, color=INK, weight=weight, linespacing=1.32,
        bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.4", fc=fc, ec=ec, lw=0.9),
    )


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=INK2, lw=0.9, shrinkA=0, shrinkB=0))


def fig1():
    """Panel a: Retrospective testing (internal benchmark); Panel b: Prospective CONSORT flow + all primary outcomes."""
    fig, ax = plt.subplots(figsize=(7.6, 9.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ---- Panel a: Retrospective testing (internal before external) ----
    ax.text(0.0, 0.994, "a  Retrospective testing on authored Medicaid test cases (unguardrailed prompt; LLM-drafted, MD-approved ratings)",
            fontsize=7.5, weight="bold", va="top")
    tbox(ax, 0.5, 0.942,
         f"{C['retro_per_model']} authored Medicaid test cases across 8 domains ({C['authored_cases_authored_n']} authored, {C['authored_cases_public_n']} public; {C['retro_n_plans']:,} total plans)")
    xs = (0.17, 0.5, 0.83)
    models = (
        ("Gemini 3.1 Pro", C["retro_cod_gemini"], C["retro_def_gemini"]),
        ("GPT-5.6", C["retro_cod_gpt"], C["retro_def_gpt"]),
        ("Claude Opus 4.8", C["retro_cod_claude"], C["retro_def_claude"]),
    )
    for x, (name, cod, dfc) in zip(xs, models):
        arrow(ax, 0.5, 0.918, x, 0.876)
        ck = cod.split(" (")[0].split("/")[0]
        dk = dfc.split(" (")[0].split("/")[0]
        tbox(ax, x, 0.844, f"{name}: {C['retro_per_model']} plans\nRule-checkable errors: {ck}\nAny deficiency: {dk}")
        arrow(ax, x, 0.808, 0.5, 0.768)

    def _short(val):
        return val.split(";")[0] + ")" if ";" in val else val

    tbox(
        ax, 0.5, 0.718,
        f"CITE (cite-1.0) checked all {C['retro_n_plans']:,} plans ({C['retro_cod_all'].split(' ')[0].split('/')[0]} strictly rule-checkable; {C['retro_sap_addendum_43'].split(' ')[0].split('/')[0]} rule- or evidence-checkable)\n"
        f"Wrong-recommendation threshold: sensitivity {_short(C['retro_cod_comm_sens'])}, specificity {_short(C['retro_cod_comm_spec'])}, accuracy {_short(C['retro_cod_comm_acc'])}, PPV {C['retro_cod_esc_ppv']}, NPV {_short(C['retro_cod_comm_npv'])}\n"
        f"Wrong-recommendation-or-missing-care threshold: sensitivity {_short(C['retro_cod_comm_om_sens'])}, specificity {_short(C['retro_cod_comm_om_spec'])}, accuracy {_short(C['retro_cod_comm_om_acc'])}, PPV {C['retro_cod_any_ppv']}, NPV {_short(C['retro_cod_comm_om_npv'])}",
        fc="#e8f0fb", fs=6.1,
    )

    # Divider
    ax.plot([0.02, 0.98], [0.656, 0.656], color="#cccccc", lw=0.8, ls="--")

    # ---- Panel b: Prospective early-stage randomized feasibility trial (CONSORT flow + all co-primary results) ----
    ax.text(0.0, 0.640, "b  Prospective early-stage randomized feasibility evaluation in live Medicaid care (NCT07718893)",
            fontsize=7.5, weight="bold", va="top")

    tbox(ax, 0.5, 0.582,
         f"Attributed Medicaid members in 4 states (OH, VA, WA, IL): {C['consort_eligible_4states_n']:,} eligible members\n"
         f"Completed multidisciplinary care-team encounters (16 July to 17 September 2026): {C['consort_trial_window_occurred_notes']:,} across {C['consort_trial_window_occurred_patients']:,} patients",
         fc="#ffffff", fs=6.3)

    # Vertical stem down to randomized box, with side arrow to exclusion box clearly separated
    arrow(ax, 0.5, 0.550, 0.5, 0.456)
    arrow(ax, 0.5, 0.503, 0.635, 0.503)
    tbox(ax, 0.81, 0.503,
         "Not entered in trial rounds\n(routine CHW/care-coord,\npharmacy-only, admin-only,\nhospice, or PI supervising)",
         fc="#faf9f6", fs=5.8, ec="#888888")

    tbox(ax, 0.5, 0.422,
         f"{C['n_total']} unique rising-risk patients discussed at physician-supervised clinical rounds\n"
         f"Randomized 1:1:1 via deterministic HMAC-SHA256 permuted blocks (block size 6); {C['n_supervising_physicians']} supervising physicians ({C['md1_total']} and {C['md2_total']} encounters)",
         fs=6.3)

    labs = (
        f"Arm 1: unassisted physician\n(usual care)\nn = {C['n_arm1']}",
        f"Arm 2: Gemini 3.1 Pro\n+ 6-part guardrails\nn = {C['n_arm2']}",
        f"Arm 3: Arm 2 guardrails\n+ live CITE verifier\nn = {C['n_arm3']} (CITE ran in {C['cite_ran_n']})",
    )
    linked = (C["linked_arm1"], C["linked_arm2"], C["linked_arm3"])
    evaluable_drafts = (
        f"n/a ({C['ph_arm1_n_evaluable']} evaluable notes)",
        f"{C['ph_arm2_n_evaluable']} evaluable drafts ({C['insufA_maj2_arm2'].split('/')[0]} insuf.)",
        f"{C['live_arm3_n_evaluable']} evaluable drafts ({C['cp1_insuf_excluded']} insuf.)",
    )
    for x, lab, lk, n, ev in zip(xs, labs, linked, (C["n_arm1"], C["n_arm2"], C["n_arm3"]), evaluable_drafts):
        arrow(ax, 0.5, 0.390, x, 0.342)
        tbox(ax, x, 0.300, lab, fs=6.3)
        arrow(ax, x, 0.258, x, 0.226)
        tbox(ax, x, 0.184, f"Analyzed (ITT): {n}\n{ev}\n30-day ADT linked: {lk}", fc="#ffffff", fs=6.0)

    # Orthogonal collector bar from Arms 2 and 3 into bottom summary box
    ax.plot([0.50, 0.50], [0.142, 0.124], color=INK2, lw=0.9)
    ax.plot([0.83, 0.83], [0.142, 0.124], color=INK2, lw=0.9)
    ax.plot([0.50, 0.83], [0.124, 0.124], color=INK2, lw=0.9)
    arrow(ax, 0.665, 0.124, 0.665, 0.106)
    tbox(
        ax, 0.5, 0.052,
        f"Live co-primary outcomes (Arm 3, n = {C['cite_ran_n']} CITE runs; {C['live_arm3_n_evaluable']} evaluable) & post hoc Arm 2 + Arm 3 pooled AI drafts (n = {C['ph_pooled_ai_n_total']}; {C['ph_pooled_ai_n_evaluable']} evaluable)\n"
        f"Flag validity: {_short(C['flag_valid'])} | Alert burden: median {C['cite_flags_median']} flags/encounter (mean {C['cite_flags_mean']}, max {C['cite_flags_max']}; ceiling ≤ {C['alert_ceiling']} met) | Signed-note action: {C['valid_flags_acted']}/9 valid flags\n"
        f"Live Arm 3 rule-checkable sensitivity: not estimable (0/0); specificity {_short(C['cp1_esc_pre_spec'])} & {_short(C['cp1_any_pre_spec'])}; PPV {C['cp1_any_pre_ppv']}; NPV 100.0%\n"
        f"Post hoc pooled AI drafts (1 live error in Arm 2): sensitivity {_short(C['ph_pooled_ai_eval_comm_om_sens'])}; specificity {_short(C['ph_pooled_ai_eval_comm_spec'])} & {_short(C['ph_pooled_ai_eval_comm_om_spec'])}; accuracy {_short(C['ph_pooled_ai_eval_comm_acc'])} & {_short(C['ph_pooled_ai_eval_comm_om_acc'])}",
        fc="#e8f0fb", fs=5.9,
    )
    save(fig, "Fig1")


def fig2():
    """Panel a visually separates retrospective test cases from live trial drafts; Panels b and c show alert burden and action."""
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.95), gridspec_kw={"width_ratios": [1.45, 1.0, 1.05]})

    # ---- Panel a: visually separated retrospective vs live checkable-error rates ----
    ax = axs[0]
    rows = [
        ("Gemini 3.1 Pro\n(retrospective)", C["retro_cod_gemini"], GRAY, 0.0),
        ("GPT-5.6\n(retrospective)", C["retro_cod_gpt"], GRAY, 0.9),
        ("Claude Opus 4.8\n(retrospective)", C["retro_cod_claude"], GRAY, 1.8),
        ("Gemini 3.1 Pro\n(live trial drafts)", C["haz_draft_total"], BLUE, 3.2),
    ]
    # Soft background tint separating retrospective vs prospective
    ax.axhspan(-0.55, 2.30, color="#f5f4f0", zorder=0)
    ax.axhspan(2.65, 3.75, color="#eef5fc", zorder=0)
    ax.axhline(2.47, color=INK2, ls="--", lw=0.8)
    ax.text(3.75, 2.47, "Different prompts, case mix & rating\nmethods (not directly comparable)",
            ha="center", va="center", fontsize=5.3, style="italic", color=INK2,
            bbox=dict(boxstyle="round,pad=0.18", fc="#ffffff", ec="none"))

    for lab, s, col, y in rows:
        k, n = kn(s)
        lo, hi = proportion_confint(k, n, method="beta")
        ax.errorbar(100 * k / n, y, xerr=[[100 * (k / n - lo)], [100 * (hi - k / n)]],
                    fmt="o", color=col, ms=4.8, capsize=2, lw=1.4, zorder=3)
        ax.text(100 * hi + 0.28, y, f"{k}/{n} ({100*k/n:.1f}%)", va="center", fontsize=6.0, color=INK)

    ax.set_yticks([r[3] for r in rows])
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.2)
    ax.set_ylim(-0.55, 3.75)
    ax.invert_yaxis()
    ax.set_xlabel("Plans with a rule-checkable error, % (95% CI)", fontsize=7.0)
    ax.set_xlim(0, 8.2)
    ax.set_title("a", loc="left", weight="bold", fontsize=8.5)

    # ---- Panel b: Alert burden distribution (live Arm 3) ----
    ax = axs[1]
    d = pd.read_csv(DATA, low_memory=False)
    f = pd.to_numeric(d[(d.arm == "gemini_guardrails_anchor") & (d.cite_used == "t")].cite_n_flags, errors="coerce").fillna(0).astype(int)
    vc = f.value_counts().sort_index()
    assert int(f.sum()) == int(C["cite_flags_total"]) and len(f) == int(C["cite_ran_n"])
    xs_b = list(range(0, 5))
    ys_b = [int(vc.get(x, 0)) for x in xs_b]
    ax.bar(xs_b, ys_b, color=BLUE, width=0.68)
    for x, y in zip(xs_b, ys_b):
        if y > 0:
            ax.text(x, y + 1.4, str(y), ha="center", fontsize=6.3, color=INK)
    ax.axvline(C["alert_ceiling"], color=ORANGE, ls="--", lw=1.0)
    ax.text(C["alert_ceiling"] + 0.14, 56, "pre-registered\nceiling\n(median ≤ 3)",
            ha="left", va="center", fontsize=5.8, color=ORANGE)
    ax.set_xlabel("Live CITE flags per encounter", fontsize=7.0)
    ax.set_ylabel("Arm 3 encounters (n = 77)", fontsize=7.0)
    ax.set_xlim(-0.6, 5.4)
    ax.set_ylim(0, 82)
    ax.set_xticks(xs_b)
    ax.set_title("b", loc="left", weight="bold", fontsize=8.5)

    # ---- Panel c: Clinician signed-note action on 9 valid flags ----
    ax = axs[2]
    om_v, om_a = C["flag_omission_valid"], C["valid_omission_acted"]
    cf_v, cf_a = C["flag_confabulation_valid"], C["valid_confab_removed"]
    ax.barh([0, 1], [om_a, cf_a], color=BLUE, height=0.52, label="Acted on in signed note (partial)")
    ax.barh([0, 1], [om_v - om_a, cf_v - cf_a], left=[om_a, cf_a], color="#c9ddf7", height=0.52, label="Not reflected in signed note")
    for y, (a_, v_) in enumerate(((om_a, om_v), (cf_a, cf_v))):
        ax.text(v_ + 0.16, y, f"{a_}/{v_}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Valid missing-care\nflags (action added?)", "Valid unsupported-statement\nflags (statement removed?)"], fontsize=6.2)
    ax.invert_yaxis()
    ax.set_xlabel("Clinically valid flags (n = 9)", fontsize=7.0)
    ax.set_xlim(0, 6.4)
    ax.legend(frameon=False, fontsize=5.8, loc="upper center", bbox_to_anchor=(0.45, -0.30), ncol=1)
    ax.set_title("c", loc="left", weight="bold", fontsize=8.5)

    fig.tight_layout()
    save(fig, "Fig2")


def fig3():
    """Symmetric exploratory & protocol between-arm contrasts (Arm 3 - Arm 2 and Arm 2 - Arm 1)."""
    rows = [
        ("Safety composite (exploratory)", "composite"),
        ("  Missed do-not-miss diagnosis", "missed_dx"),
        ("  Under-triage", "undertriage"),
        ("  Missed escalation", "missed_escalation"),
        ("Over-escalation (protocol, +5-pp margin)", "over_esc"),
        ("Appropriate escalation (coherent, protocol)", "coh_approp_esc"),
        ("30-day ED visit (exploratory)", "ed"),
        ("30-day hospitalization (exploratory)", "hosp"),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    for i, (lab, k) in enumerate(rows):
        vals = [
            (-0.18, float(C[f"{k}_rd32"]), *rng(C[f"{k}_rd32_ci"]), BLUE),
            (0.18, float(C[f"{k}_rd21"]), *rng(C[f"{k}_rd21_ci"]), ORANGE),
        ]
        for off, e, lo, hi, col in vals:
            ax.errorbar(e, i + off, xerr=[[e - lo], [hi - e]], fmt="o", color=col, ms=4.2, capsize=2, lw=1.35)

    ax.axvline(0, color=INK2, lw=0.9)
    # Mark protocol 5-pp over-escalation margin lightly on the over-escalation row
    ax.plot([5.0, 5.0], [3.65, 4.35], color="#b22222", ls=":", lw=1.2)
    ax.text(5.4, 4.0, "+5 pp margin", fontsize=5.8, color="#b22222", va="center")

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.0)
    ax.invert_yaxis()
    ax.set_xlabel("Risk difference, percentage points (95% Newcombe CI; underpowered exploratory contrasts)", fontsize=7.2)
    ax.set_xlim(-24, 26)
    ax.plot([], [], "o", color=BLUE, label="Arm 3 (guardrails + CITE) minus Arm 2 (guardrails)")
    ax.plot([], [], "o", color=ORANGE, label="Arm 2 (guardrails) minus Arm 1 (unassisted)")
    ax.legend(frameon=False, fontsize=6.6, loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=2)
    fig.tight_layout()
    save(fig, "Fig3")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fig1()
    fig2()
    fig3()
    print("R1 figures written to", FIG)
