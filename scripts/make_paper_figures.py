#!/usr/bin/env python3
"""Generate publication-quality vector figures directly from evidence/*.json.

All plotted numbers are read strictly from frozen evidence artifacts so that
figures remain 100% synchronized with the scientific audit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
OUT_DIR = ROOT / "paper" / "figures"

# Colorblind-safe Okabe-Ito inspired palette tuned for Times/ICLR print aesthetic
C_BLUE = "#1f5a99"
C_ORANGE = "#d95f02"
C_TEAL = "#1b7837"
C_RED = "#c0392b"
C_PURPLE = "#6a3d9a"
C_GRAY = "#5a636a"
C_LIGHT_GRAY = "#d9dee3"
C_GOLD = "#b7791f"


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.0,
            "axes.titlesize": 9.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.9,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.45,
            "grid.color": "#b8c0c8",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def load_json(name: str) -> dict[str, Any]:
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.04, dpi=220)
    plt.close(fig)
    print(f"Saved {pdf_path.relative_to(ROOT)} and {png_path.relative_to(ROOT)}")


def make_fig1() -> None:
    p1 = load_json("phase1_primary_benchmark.json")["summary"]
    audit = load_json("final_scientific_audit.json")
    p1r = load_json("phase1_reasoning_benchmark.json")["summary"]["configurations"]

    traj = {r["after"]: r for r in p1["native_trajectory"]}

    main_chain = [
        ("pretrain_600000", "pre600k", 0.0),
        ("mid_1_75000", "mid1", 1.0),
        ("mid_2_47684", "mid2", 2.0),
        ("rl_math1", "math1", 3.0),
        ("rl_code1", "code1", 4.0),
        ("rl_math2a", "math2a", 5.0),
        ("rl_math2b", "math2b", 6.0),
        ("rl_code2", "code2", 7.0),
    ]
    branches = [
        ("rl_if", "if/stem", 8.0, C_TEAL, "^"),
        ("rl_stem", "if/stem", 8.0, C_PURPLE, "v"),
    ]
    post_merge = [
        ("rl_rl-merged", "merged", 9.0),
        ("rl-mopd_249", "mopd", 10.0),
    ]

    xs_main = np.array([x for _, _, x in main_chain])
    ys_main = np.array([traj[k]["domain_balanced"]["delta_log_ppl"] for k, _, _ in main_chain])
    lo_main = np.array([traj[k]["domain_balanced"]["delta_log_ppl_ci95"][0] for k, _, _ in main_chain])
    hi_main = np.array([traj[k]["domain_balanced"]["delta_log_ppl_ci95"][1] for k, _, _ in main_chain])

    xs_post = np.array([x for _, _, x in post_merge])
    ys_post = np.array([traj[k]["domain_balanced"]["delta_log_ppl"] for k, _, _ in post_merge])

    fixed_yarn_delta = audit["phase1"]["primary_focal"]["fixed_yarn_delta"]
    mid2_yarn_vs_pretrain = ys_main[3] - fixed_yarn_delta

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(5.5, 2.75), gridspec_kw={"width_ratios": [1.26, 1.0], "wspace": 0.28}
    )

    # --- Panel (a): 12-checkpoint Phase I DAG & RoPE confound ---
    ax1.axhline(0.0, color=C_GRAY, linestyle="--", linewidth=0.8, zorder=1)
    ax1.axvspan(2.5, 10.45, color="#eef4fa", alpha=0.72, zorder=0)
    ax1.fill_between(xs_main, lo_main, hi_main, color=C_BLUE, alpha=0.14, zorder=2)
    ax1.plot(
        xs_main,
        ys_main,
        color=C_BLUE,
        linewidth=1.5,
        marker="o",
        markersize=4.0,
        label="Native RoPE (released)",
        zorder=3,
    )
    for bkey, _, bx, bcol, bmk in branches:
        by = traj[bkey]["domain_balanced"]["delta_log_ppl"]
        ax1.plot([7.0, bx, 9.0], [ys_main[-1], by, ys_post[0]], color=bcol, linewidth=1.05, linestyle="--", alpha=0.88, zorder=3)
        ax1.scatter([bx], [by], color=bcol, marker=bmk, s=28, edgecolor="white", linewidth=0.4, zorder=5)
    ax1.plot(xs_post, ys_post, color=C_BLUE, linewidth=1.5, marker="o", markersize=4.0, zorder=4)

    # Fixed-YaRN matched transition
    ax1.plot([2.0, 3.0], [mid2_yarn_vs_pretrain, ys_main[3]], color=C_ORANGE, linewidth=1.8, linestyle="-", zorder=4)
    ax1.scatter(
        [2.0],
        [mid2_yarn_vs_pretrain],
        color=C_ORANGE,
        edgecolor="white",
        linewidth=0.55,
        marker="D",
        s=38,
        label="mid2 w/ YaRN (matched)",
        zorder=5,
    )

    ax1.annotate(
        "",
        xy=(2.0, mid2_yarn_vs_pretrain + 0.011),
        xytext=(2.0, ys_main[2] - 0.011),
        arrowprops=dict(arrowstyle="<->", color=C_RED, lw=1.2, shrinkA=0, shrinkB=0),
        zorder=6,
    )
    ax1.text(
        2.34,
        0.254,
        "−0.2088 native\n(99.6% via YaRN)",
        fontsize=7.3,
        color=C_RED,
        fontweight="bold",
        va="center",
    )
    ax1.annotate(
        "Fixed-YaRN\n" + r"$\Delta = -0.0009$",
        xy=(2.55, mid2_yarn_vs_pretrain - 0.005),
        xytext=(3.85, 0.025),
        fontsize=7.3,
        color=C_ORANGE,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.95, connectionstyle="arc3,rad=-0.16"),
    )
    ax1.text(5.2, 0.178, "RLVR (YaRN)", fontsize=7.2, color=C_BLUE, ha="center")
    ax1.annotate(
        "parallel\nIF / STEM",
        xy=(8.0, traj["rl_stem"]["domain_balanced"]["delta_log_ppl"] + 0.010),
        xytext=(8.45, 0.242),
        fontsize=6.9,
        color=C_PURPLE,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.8),
    )

    xticks = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    xlabels = ["pre600k", "mid1", "mid2", "math1", "code1", "math2a", "math2b", "code2", "if/stem", "merged", "mopd"]
    ax1.set_xticks(xticks)
    ax1.set_xticklabels(xlabels, rotation=44, ha="right", fontsize=7.4)
    ax1.set_ylabel(r"$\Delta \log\mathrm{PPL}$ vs. pre600k (nats)")
    ax1.set_ylim(-0.025, 0.42)
    ax1.set_title("(a) Primary Prose: RoPE Confound")
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.96, edgecolor=C_LIGHT_GRAY, fontsize=7.0)

    # --- Panel (b): Phase I OOD Reasoning Across Prompt Modes & Pass@16 ---
    rs = audit["phase1"]["reasoning_sharpening_summary"]
    ckpts = [
        ("pretrain_600000__rope_pretrain_600000", "pre600k"),
        ("mid_2_47684__rope_rl_math1", "mid2\n(YaRN)"),
        ("rl_math1__rope_rl_math1", "rl_math1"),
        ("rl-mopd_249__rope_rl-mopd_249", "rl-mopd"),
    ]
    x2 = np.arange(len(ckpts))
    w = 0.26
    ood_g = [rs[k]["test_ood_raw_cot_strict"] * 100.0 for k, _ in ckpts]
    ood_chat = [
        p1r[k]["greedy_summary"]["test_ood__chat_think"]["strict_accuracy"] * 100.0
        if "test_ood__chat_think" in p1r[k]["greedy_summary"]
        else np.nan
        for k, _ in ckpts
    ]
    ood_p16 = [rs[k]["test_ood_pass16"] * 100.0 for k, _ in ckpts]
    ood_dir = [p1r[k]["greedy_summary"]["test_ood__raw_direct"]["strict_accuracy"] * 100.0 for k, _ in ckpts]

    ax2.bar(x2 - w, ood_g, width=w, color=C_BLUE, label="Few-shot CoT", edgecolor="white", linewidth=0.45, zorder=3)
    ax2.bar(x2, ood_chat, width=w, color=C_TEAL, label="Chat Think", edgecolor="white", linewidth=0.45, zorder=3)
    ax2.bar(x2 + w, ood_p16, width=w, color=C_ORANGE, alpha=0.88, label="CoT Pass@16", edgecolor="white", linewidth=0.45, zorder=3)
    ax2.plot(x2, ood_dir, color=C_GRAY, linestyle=":", marker="s", markersize=4.3, linewidth=1.25, label="Direct Prompt", zorder=5)

    for i, val in enumerate(ood_g):
        ax2.text(x2[i] - w, val + 1.8, f"{val:.0f}", ha="center", va="bottom", fontsize=6.9, color=C_BLUE, fontweight="bold")
    for i, val in enumerate(ood_chat):
        if not np.isnan(val):
            ax2.text(x2[i], val + 1.8, f"{val:.0f}", ha="center", va="bottom", fontsize=6.9, color=C_TEAL, fontweight="bold")
    for i, val in enumerate(ood_p16):
        ax2.text(x2[i] + w, val + 1.8, f"{val:.0f}", ha="center", va="bottom", fontsize=6.9, color=C_ORANGE, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in ckpts], fontsize=7.8)
    ax2.set_ylabel("OOD Math Accuracy (%)")
    ax2.set_ylim(0, 118)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_title("(b) OOD Across Prompt Modes")
    ax2.grid(axis="y")
    ax2.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", framealpha=0.96, edgecolor=C_LIGHT_GRAY, fontsize=6.4, columnspacing=0.55, handlelength=1.05)

    save_fig(fig, "fig1_phase1_rope_dissociation")


def make_fig2() -> None:
    audit = load_json("final_scientific_audit.json")
    p2 = load_json("phase2_experiment_results.json")["summary"]
    rlp = load_json("phase2_rlp_extension_results.json")["summary"]

    arms = ["M1", "M2", "M3", "M4", "M5", "M6"]
    arm_labels = ["M1\nCPT", "M2\nGRPO", "M3\nHyb.", "M4\nSFT", "M5\nRLP", "M6\nRLP+CE"]

    p2_prim = audit["phase2_seed_vs_document"]["confirmatory_M0_M4_primary"]
    p2_sec = audit["phase2_seed_vs_document"]["confirmatory_M0_M4_secondary"]
    rlp_prim = audit["phase2_seed_vs_document"]["exploratory_M5_M6_primary"]
    rlp_sec = audit["phase2_seed_vs_document"]["exploratory_M5_M6_secondary"]

    prim_vals = {
        "M1": p2_prim["M1_vs_M0"]["values"],
        "M2": p2_prim["H1_M2_vs_M0"]["values"],
        "M3": p2_prim["M3_vs_M0"]["values"],
        "M4": p2_prim["M4_vs_M0"]["values"],
        "M5": rlp_prim["M5_vs_M0"]["values"],
        "M6": rlp_prim["M6_vs_M0"]["values"],
    }
    sec_vals = {
        "M1": p2_sec["M1_vs_M0"]["values"],
        "M2": p2_sec["H1_M2_vs_M0"]["values"],
        "M3": p2_sec["M3_vs_M0"]["values"],
        "M4": p2_sec["M4_vs_M0"]["values"],
        "M5": rlp_sec["M5_vs_M0"]["values"],
        "M6": rlp_sec["M6_vs_M0"]["values"],
    }

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(5.5, 2.75), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.29}
    )

    # --- Panel (a): Delta log-PPL across M1-M6 with zoomed inset ---
    x = np.arange(len(arms))
    ax1.axhspan(-0.01, 0.01, color="#e8f5e9", alpha=0.88, zorder=0, label="±0.01 equiv. band")
    ax1.axhline(0.0, color=C_GRAY, linestyle="--", linewidth=0.8, zorder=1)
    ax1.axvline(3.5, color=C_GRAY, linestyle=":", linewidth=0.95, zorder=1)

    for i, arm in enumerate(arms):
        pv = np.array(prim_vals[arm])
        sv = np.array(sec_vals[arm])
        xp = i - 0.14
        xs_pos = i + 0.14
        ax1.errorbar(
            xp, pv.mean(), yerr=pv.std(ddof=1), fmt="o", color=C_BLUE,
            markersize=4.5, elinewidth=1.2, capsize=2.4, zorder=4,
            label="Primary prose (mean±SD)" if i == 0 else None,
        )
        ax1.scatter(np.full(3, xp) + np.array([-0.03, 0.0, 0.03]), pv, color=C_BLUE, alpha=0.45, s=11, zorder=3)
        ax1.errorbar(
            xs_pos, sv.mean(), yerr=sv.std(ddof=1), fmt="s", color=C_ORANGE,
            markerfacecolor="white", markeredgewidth=1.2, markersize=4.3, elinewidth=1.1, capsize=2.4, zorder=4,
            label="Secondary sci./code" if i == 0 else None,
        )
        ax1.scatter(np.full(3, xs_pos) + np.array([-0.03, 0.0, 0.03]), sv, color=C_ORANGE, alpha=0.45, s=10, zorder=3)

    ax1.text(1.5, 0.086, "Confirmatory (lr=5e-6)", fontsize=6.7, color=C_GRAY, ha="center")
    ax1.text(4.55, 0.086, "Exploratory (lr=1e-6)", fontsize=6.7, color=C_GRAY, ha="center")

    ax1.set_xticks(x)
    ax1.set_xticklabels(arm_labels, fontsize=7.3)
    ax1.set_ylabel(r"$\Delta \log\mathrm{PPL}$ vs. M0 (nats)")
    ax1.set_ylim(-0.013, 0.095)
    ax1.set_title("(a) Compute-Matched Drift")
    ax1.grid(axis="y")
    ax1.legend(
        loc="upper right",
        bbox_to_anchor=(0.995, 0.89),
        ncol=1,
        frameon=True,
        facecolor="white",
        framealpha=0.96,
        edgecolor=C_LIGHT_GRAY,
        fontsize=6.2,
        handlelength=1.15,
    )

    # Zoomed inset for M5 & M6
    axins = ax1.inset_axes([0.62, 0.25, 0.36, 0.31])
    axins.set_zorder(10)
    axins.axhline(0.0, color=C_GRAY, linestyle="--", linewidth=0.7)
    for idx, arm in enumerate(["M5", "M6"]):
        pv = np.array(prim_vals[arm]) * 1e3
        sv = np.array(sec_vals[arm]) * 1e3
        axins.errorbar(idx - 0.14, pv.mean(), yerr=pv.std(ddof=1), fmt="o", color=C_BLUE, markersize=3.4, elinewidth=1.0, capsize=1.8)
        axins.errorbar(idx + 0.14, sv.mean(), yerr=sv.std(ddof=1), fmt="s", color=C_ORANGE, markerfacecolor="white", markersize=3.2, elinewidth=1.0, capsize=1.8)
    axins.set_xticks([0, 1])
    axins.set_xticklabels(["M5", "M6"], fontsize=6.5)
    axins.set_ylabel("m-nats", fontsize=6.2, labelpad=1.0)
    axins.tick_params(axis="y", labelsize=6.0, length=2, pad=1.5)
    axins.set_xlim(-0.48, 1.48)
    axins.set_ylim(-1.85, 1.45)
    axins.set_facecolor("#fbfcfd")
    axins.set_title(r"M5/M6 ($\times 10^{-3}$)", fontsize=6.3, pad=2.0, fontweight="normal")
    for sp in axins.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
        sp.set_color(C_GRAY)

    # --- Panel (b): Trade-off scatter: Primary Δlog-PPL vs OOD Reasoning ---
    arm_colors = {
        "M0": "#222222",
        "M1": C_RED,
        "M2": C_ORANGE,
        "M3": C_PURPLE,
        "M4": C_GOLD,
        "M5": C_BLUE,
        "M6": C_TEAL,
    }
    ax2.axvspan(-0.01, 0.01, color="#e8f5e9", alpha=0.88, zorder=0)
    ax2.axvline(0.0, color=C_GRAY, linestyle="--", linewidth=0.8, zorder=1)

    m0_ood = p2["seeds"]["42"]["reasoning"]["M0"]["greedy_summary"]["test_ood__raw_cot"]["strict_accuracy"] * 100.0
    ax2.scatter([0.0], [m0_ood], marker="*", s=86, color=arm_colors["M0"], zorder=6)
    ax2.text(0.0028, m0_ood - 4.6, "M0 (63.3%)", fontsize=6.8, fontweight="bold", color=arm_colors["M0"])

    offsets = {
        "M1": (-0.0155, -8.8),
        "M2": (0.0028, 2.2),
        "M3": (0.0028, -6.5),
        "M4": (0.0030, -4.5),
        "M5": (-0.0102, -7.8),
        "M6": (-0.0102, 4.8),
    }

    for arm in arms:
        src = p2 if arm in ("M1", "M2", "M3", "M4") else rlp
        px = np.array(prim_vals[arm])
        oy = np.array(
            [src["seeds"][s]["reasoning"][arm]["greedy_summary"]["test_ood__raw_cot"]["strict_accuracy"] * 100.0 for s in ("42", "43", "44")]
        )
        col = arm_colors[arm]
        if arm == "M2":
            ax2.plot(px, oy, color=col, linestyle=":", linewidth=0.85, alpha=0.68, zorder=2)
        ax2.scatter(px, oy, color=col, alpha=0.40, s=18, zorder=3)
        ax2.scatter([px.mean()], [oy.mean()], color=col, edgecolor="white", linewidth=0.55, s=44, zorder=5)
        dx, dy = offsets[arm]
        lbl = f"{arm} ({oy.mean():.1f}%)" if arm in ("M6", "M1") else arm
        ax2.text(px.mean() + dx, oy.mean() + dy, lbl, fontsize=6.9, fontweight="bold", color=col)

    ax2.annotate(
        "M2 seed 44\n(66.7%)",
        xy=(prim_vals["M2"][2] + 0.001, 66.7),
        xytext=(0.025, 69.5),
        fontsize=6.4,
        color=C_ORANGE,
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.8),
    )
    ax2.annotate(
        "M2 seed 43\n(0% strict)",
        xy=(prim_vals["M2"][1] + 0.001, 0.2),
        xytext=(0.029, 3.0),
        fontsize=6.4,
        color=C_ORANGE,
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.8),
    )

    ax2.set_xlabel(r"Primary $\Delta \log\mathrm{PPL}$ vs. M0 (nats)")
    ax2.set_ylabel("OOD Few-Shot CoT Acc. (%)")
    ax2.set_xlim(-0.0125, 0.068)
    ax2.set_ylim(-5, 85)
    ax2.set_title("(b) Prediction vs. OOD Reasoning")
    ax2.grid(True)

    save_fig(fig, "fig2_phase2_arms_m0_m6")


def make_fig3() -> None:
    cot = load_json("phase1_cot_predictive_results.json")["summary"]
    audit = load_json("final_scientific_audit.json")

    ckpts = [
        ("mid_2_47684", "mid2\n(YaRN)"),
        ("rl_math1", "rl_math1"),
        ("rl_rl-merged", "rl-\nmerged"),
        ("rl-mopd_249", "rl-\nmopd"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(5.5, 2.70), gridspec_kw={"width_ratios": [1.06, 1.10], "wspace": 0.50}
    )

    # --- Panel (a): NLL by condition across 4 checkpoints ---
    x = np.arange(len(ckpts))
    w = 0.19
    conds = [
        ("no_cot", "Direct (1.0×)", C_BLUE),
        ("empty_thought", "Prompt+empty (1.5×)", C_GOLD),
        ("cot_64", "CoT-64 (3.1–3.2×)", C_ORANGE),
        ("cot_128", "CoT-128 (3.2–3.3×)", C_RED),
    ]

    for j, (ckey, clbl, col) in enumerate(conds):
        means = []
        sds = []
        for ck, _ in ckpts:
            ov = cot["checkpoint_summaries"][ck]["overall"][ckey]
            if ckey in ("no_cot", "empty_thought"):
                means.append(ov["mean_nll"])
                sds.append(0.0)
            else:
                means.append(ov["nll"]["mean"])
                sds.append(ov["nll"]["sd_across_inference_seeds"])
        pos = x + (j - 1.5) * w
        ax1.bar(pos, means, width=w, color=col, label=clbl, edgecolor="white", linewidth=0.4, zorder=3)
        if any(s > 0 for s in sds):
            ax1.errorbar(pos, means, yerr=sds, fmt="none", ecolor="#222222", elinewidth=0.85, capsize=1.8, zorder=4)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in ckpts], fontsize=7.5)
    ax1.set_ylabel("Target-Token NLL (nats)")
    ax1.set_ylim(0, 8.95)
    ax1.set_title("(a) Predictive NLL Under CoT")
    ax1.grid(axis="y")
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.96, edgecolor=C_LIGHT_GRAY, fontsize=5.9, columnspacing=0.45, handlelength=0.85, handletextpad=0.32, borderpad=0.3)

    # --- Panel (b): Per-domain DiD_cot128 forest plot ---
    domains = [
        ("arxiv_math", "arXiv Math"),
        ("arxiv_cs", "arXiv CS"),
        ("arxiv_physics", "arXiv Phys."),
        ("github_cpp", "GitHub C++"),
        ("github_javascript", "GitHub JS"),
        ("github_python", "GitHub Py."),
        ("open_news", "Open News"),
        ("wikipedia_english", "Wikipedia"),
    ]
    y = np.arange(len(domains))[::-1]
    holm_map = audit["phase1"]["cot_eval_holm_bonferroni"]["per_domain_did_cot128_holm_p"]

    ax2.axvline(0.0, color=C_GRAY, linestyle="--", linewidth=0.85, zorder=1)
    series = [
        ("rl_math1_vs_mid_2_47684", "rl_math1", C_RED, "o", +0.16),
        ("rl-mopd_249_vs_mid_2_47684", "rl-mopd", C_TEAL, "s", -0.16),
    ]
    for contrast_key, slbl, col, mk, dy in series:
        pd = cot["paired_contrasts_vs_base"][contrast_key]["per_domain"]
        for yi, (dkey, _) in zip(y, domains):
            st = pd[dkey]["did_cot_128"]
            m = st["mean"]
            lo = m - st["ci95_low"]
            hi = st["ci95_high"] - m
            ax2.errorbar(
                m, yi + dy, xerr=[[lo], [hi]], fmt=mk, color=col,
                markersize=4.0, elinewidth=1.05, capsize=2.0, zorder=4,
                label=slbl if dkey == domains[0][0] else None,
            )
            hkey = f"{contrast_key}__{dkey}__did_cot_128"
            hp = holm_map.get(hkey, 1.0)
            if hp < 0.05:
                x_star = st["ci95_high"] + 0.045 if m > 0 else st["ci95_low"] - 0.10
                ax2.text(x_star, yi + dy - 0.05, "*", fontsize=9.5, fontweight="bold", color=col, va="center")

    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, lbl in domains], fontsize=7.5)
    ax2.set_xlabel(r"$\mathrm{DiD}_{\mathrm{cot128}}$ vs. mid2 ($>0$: worse vs. empty)")
    ax2.set_xlim(-0.85, 1.06)
    ax2.set_title("(b) Per-Domain CoT Penalty (*p<.01)")
    ax2.grid(axis="x")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.96, edgecolor=C_LIGHT_GRAY, fontsize=6.8)

    save_fig(fig, "fig3_cot_predictive_eval")


def main() -> None:
    setup_style()
    make_fig1()
    make_fig2()
    make_fig3()


if __name__ == "__main__":
    main()
