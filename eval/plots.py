"""Report figures (#31) from the final evaluation and the ablations. Reads results only, never logs or race data.

    python -m eval.plots                                  # docs/final-results-runs.jsonl -> docs/figures/
    python -m eval.plots --runs results/TAG/runs.jsonl --out OUT

Figures (each as .png and .pdf):
- time_vs_real:  every timed run's race time against the real strategy, per system, with median and IQR
- places:        share of runs finishing ahead of / level with / behind the real strategy
- race_heatmap:  median time against the real strategy, per race and system
- paired:        multi-agent against single agent on the same race, driver and seed
- cost:          LLM cost per run against median time (docs/final-results.md, "Cost")
- ablation:      event routing / fixed routing / code mode (docs/ablation-results.md, "Every run")

Times are compared only between runs that finished as many laps as the real strategy (eval/run.py);
places use every run. Negative time = faster than the real team.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

RUNS = Path("docs/final-results-runs.jsonl")
RESULTS_MD = Path("docs/final-results.md")
ABLATION_MD = Path("docs/ablation-results.md")
SAME_RULES = Path("docs/final-results-single-with-rules.jsonl")   # the single agent with multi's rules
OUT = Path("docs/figures")

# One colour per system, fixed (dataviz reference palette, categorical slots 1-4 in order; validated
# light-mode, adjacent CVD dE >= 11.8). Systems are also named on every axis, so colour never carries
# identity alone.
SYSTEMS = {"multi_agent": ("Multi-agent", "#257de0"), "single_agent": ("Single agent", "#f47230"),
           "optimiser": ("Optimiser", "#00b894"), "rule_based": ("Rule-based", "#f2a600")}
FASTER, LEVEL, SLOWER = "#257de0", "#c4c4c4", "#ec4647"      # diverging pair, grey midpoint
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("faster_slower", ["#1757ac", "#84b9f3", "#efefef", "#f4a3a3", "#c0392b"])
RACES = {"2026_budapest": "Budapest", "2026_madrid": "Madrid", "2026_marina_bay": "Marina Bay",
         "2026_monza": "Monza", "2026_spa_francorchamps": "Spa", "2026_spielberg": "Spielberg",
         "2026_zandvoort": "Zandvoort"}
VERSIONS = {"normal": "Event routing\n(tools)", "fixed": "Fixed routing\n(tools)", "code": "Event routing\n(code mode)"}

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100, "savefig.bbox": "tight",
})


# ---------- data ----------

def load_runs(path: Path | str = RUNS) -> pd.DataFrame:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    df["dt_vs_real_sim"] = pd.to_numeric(df["dt_vs_real_sim"], errors="coerce")
    if "rule_broken" in df:                  # broken runs are scored on neither time nor place
        df = df[~df["rule_broken"].fillna(False).astype(bool)]
    return df[df["system"].isin(SYSTEMS)]


def _md_rows(text: str, section: str) -> list[list[str]]:
    """The body rows of the first table under `## section`, cells stripped (header and rule skipped)."""
    m = re.search(rf"^## {re.escape(section)}\b.*?$(.*?)(?=^## |\Z)", text, re.S | re.M)
    if not m:
        raise ValueError(f"no '## {section}' section")
    lines = [ln for ln in m.group(1).splitlines() if ln.startswith("|")]
    return [[c.strip() for c in ln.strip("|").split("|")] for ln in lines[2:]]


def _num(s: str) -> float:
    """'$4.73' / '28.8M' / '7,863' / '−2.9 s' -> float (M = millions)."""
    s = s.replace("−", "-").replace("$", "").replace(",", "").replace("s", "").strip()
    return float(s[:-1]) * 1e6 if s.endswith("M") else float(s)


def load_cost(path: Path | str = RESULTS_MD) -> dict[str, float]:
    """Cost per run ($) per plotted LLM system, from the final results' Cost table (other rows skipped)."""
    return {r[0]: _num(r[6]) for r in _md_rows(Path(path).read_text(), "Cost") if r[0] in SYSTEMS}


def load_ablation(path: Path | str = ABLATION_MD) -> tuple[pd.DataFrame, dict[str, float]]:
    """Per-run time vs real for each ablation version (excluded rows in italics are skipped),
    and total tokens per version."""
    text = Path(path).read_text()
    runs = []
    for r in _md_rows(text, "Every run"):
        if r[0].startswith("*"):
            continue
        for version, cell in zip(VERSIONS, r[1:4]):
            m = re.search(r"([+−-]\d+(?:\.\d+)?) s", cell)
            if m:
                runs.append({"pair": r[0], "version": version, "dt": _num(m.group(1))})
    tokens = {r[0]: _num(r[-1]) for r in _md_rows(text, "Summary")}
    return pd.DataFrame(runs), tokens


# ---------- figures ----------

def _s(v: float, fmt: str = "+.1f") -> str:
    """Signed number with a real minus sign (matplotlib's ticks use one too); zero has no sign."""
    out = format(v, fmt)
    return out.lstrip("+-") if float(out) == 0 else out.replace("-", "\u2212")


def _zero_line(ax, vertical=True, label="real team"):
    (ax.axvline if vertical else ax.axhline)(0, color=INK, lw=1, zorder=1)
    if label:
        if vertical:
            ax.annotate(label, (0, 0), xycoords=("data", "axes fraction"), xytext=(3, 3),
                        textcoords="offset points", va="bottom", fontsize=8.5, color=MUTED)
        else:
            ax.annotate(label, (1, 0), xycoords=("axes fraction", "data"), xytext=(-2, 3),
                        textcoords="offset points", ha="right", fontsize=8.5, color=MUTED)


def _order(df: pd.DataFrame) -> list[str]:
    """Systems by median time vs real, best first."""
    return list(df.groupby("system")["dt_vs_real_sim"].median().sort_values().index)


def _dot_rows(ax, groups: list[tuple[str, np.ndarray, str]], xlabel: str, rng: np.random.Generator):
    """One row per group: jittered runs, the IQR as a bar, the median as a tick with its value."""
    for i, (label, vals, color) in enumerate(groups):
        y = np.full(len(vals), i) + rng.uniform(-0.18, 0.18, len(vals))
        ax.scatter(vals, y, s=18, color=color, alpha=0.55, edgecolor="white", linewidth=0.6, zorder=2)
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        ax.plot([q1, q3], [i, i], color=INK, lw=2, solid_capstyle="round", zorder=3)
        ax.plot([med], [i], marker="|", markersize=16, markeredgewidth=2.5, color=INK, zorder=4)
        ax.annotate(f"median {_s(med)} s", (med, i), xytext=(0, 13), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylim(len(groups) - 0.5, -0.6)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(axis="y", length=0)


def fig_time_vs_real(df: pd.DataFrame, note: str | None = None):
    timed = df.dropna(subset=["dt_vs_real_sim"])
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    groups = []
    for s in _order(timed):
        vals = timed.loc[timed.system == s, "dt_vs_real_sim"].to_numpy()
        name, color = SYSTEMS[s]
        groups.append((f"{name}\n({len(vals)} runs)", vals, color))
    _dot_rows(ax, groups, "Race time vs the real team's strategy (s)  ·  negative = faster", np.random.default_rng(0))
    _zero_line(ax)
    ax.set_title("Race time against the real team, every timed run")
    if note:
        fig.text(0.01, -0.06, note, fontsize=8.5, color=MUTED)
    return fig


def same_rules_note(path: Path | str = SAME_RULES) -> str | None:
    """Caption for the single agent rerun with the multi-agent's rules, which isn't plotted."""
    if not Path(path).exists():
        return None
    d = pd.DataFrame([json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()])
    lapped = int((pd.to_numeric(d["laps_down_vs_real_sim"], errors="coerce") > 0).sum())
    return (f"Not shown: the single agent with the multi-agent's rules made {d['stops'].map(len).mean():.1f} stops a race "
            f"and was lapped in {lapped} of {len(d)} runs (docs/final-results.md).")


def fig_places(df: pd.DataFrame):
    order = _order(df.dropna(subset=["dt_vs_real_sim"]))
    fig, ax = plt.subplots(figsize=(7.5, 2.9))
    for i, s in enumerate(order):
        d = df.loc[df.system == s, "dpos_vs_real_sim"]
        parts = [((d < 0).mean(), FASTER, "ahead"), ((d == 0).mean(), LEVEL, "level"), ((d > 0).mean(), SLOWER, "behind")]
        left = 0.0
        for share, color, _ in parts:
            ax.barh(i, share, left=left, color=color, edgecolor="white", linewidth=2, height=0.6)
            if share >= 0.06:
                ax.text(left + share / 2, i, f"{share:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if color != LEVEL else INK)
            left += share
    ax.set_yticks(range(len(order)), [f"{SYSTEMS[s][0]}\n({(df.system == s).sum()} runs)" for s in order])
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (FASTER, LEVEL, SLOWER)]
    ax.legend(handles, ["finished ahead of the real team", "same place", "behind"], ncol=3, frameon=False,
              loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9, handlelength=1, columnspacing=1.2)
    ax.set_title("Finishing place against the real team, every run", pad=24)
    return fig


def fig_race_heatmap(df: pd.DataFrame, clip: float = 20.0):
    timed = df.dropna(subset=["dt_vs_real_sim"])
    order = _order(timed)
    table = timed.pivot_table(index="race_id", columns="system", values="dt_vs_real_sim", aggfunc="median")
    table = table.loc[[r for r in RACES if r in table.index], order]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.imshow(table.to_numpy(), cmap=DIVERGING, vmin=-clip, vmax=clip, aspect="auto")
    for (i, j), v in np.ndenumerate(table.to_numpy()):
        if np.isnan(v):
            continue
        ax.text(j, i, _s(v), ha="center", va="center", fontsize=9,
                color="white" if abs(v) > clip * 0.6 else INK)
    ax.set_xticks(range(len(order)), [SYSTEMS[s][0] for s in order])
    ax.set_yticks(range(len(table)), [RACES[r] for r in table.index])
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(order)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(table)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    ax.set_title(f"Median race time vs the real team, by race (s)\nblue = faster, red = slower; "
                 f"colour capped at ±{clip:.0f} s", pad=30, fontsize=10)
    return fig


def fig_paired(df: pd.DataFrame, a: str = "multi_agent", b: str = "single_agent"):
    key = ["race_id", "driver", "seed"]
    pa = df[df.system == a].set_index(key)["dt_vs_real_sim"]
    pb = df[df.system == b].set_index(key)["dt_vs_real_sim"]
    both = pd.concat([pa.rename("a"), pb.rename("b")], axis=1).dropna()
    lim = float(np.ceil(max(both.abs().max().max(), 10) / 10) * 10)
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.fill_between([-lim, lim], [-lim, lim], [-lim, -lim], color=SYSTEMS[a][1], alpha=0.06, lw=0)
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=1, ls="--")
    ax.scatter(both.b, both.a, s=26, color=SYSTEMS[a][1], edgecolor="white", linewidth=0.8, zorder=3)
    better, same = int((both.a < both.b).sum()), int((both.a == both.b).sum())
    ax.text(lim * 0.95, -lim * 0.9, f"{SYSTEMS[a][0]} faster\n{better} of {len(both)} pairs", ha="right",
            va="bottom", fontsize=9, color=INK)
    ax.text(-lim * 0.95, lim * 0.9, f"{SYSTEMS[b][0]} faster\n{len(both) - better - same} of {len(both)} pairs",
            ha="left", va="top", fontsize=9, color=INK)
    ax.annotate(f"{same} the same\n(on the line)", (lim * 0.45, lim * 0.45), xytext=(-6, 6), textcoords="offset points",
                ha="right", va="bottom", fontsize=9, color=MUTED)
    diff = both.a - both.b
    ax.set_title(f"{SYSTEMS[a][0]} vs {SYSTEMS[b][0]}, same race, driver and seed\n"
                 f"mean difference {_s(diff.mean())} s, median {_s(diff.median())} s", fontsize=10)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{SYSTEMS[b][0]}: time vs real team (s)")
    ax.set_ylabel(f"{SYSTEMS[a][0]}: time vs real team (s)")
    ax.grid(color=GRID, lw=0.8, zorder=0)
    return fig


def fig_cost(df: pd.DataFrame, cost: dict[str, float]):
    med = df.dropna(subset=["dt_vs_real_sim"]).groupby("system")["dt_vs_real_sim"].median()
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    shown = [s for s in SYSTEMS if s in med]
    span = max(med.max() - med.min(), 4.0)
    for s in shown:
        name, color = SYSTEMS[s]
        x = cost.get(s, 0.0)
        ax.scatter(x, med[s], s=70, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        # Labels sit beside their point; where two points share a height, the cheaper one's label goes
        # below its point and the costlier one's above, so they don't run into each other.
        near = [t for t in shown if t != s and abs(med[t] - med[s]) < span * 0.05]
        dy = 0 if not near else (9 if all(cost.get(t, 0.0) < x for t in near) else -9)
        ax.annotate(f"{name}\n${x:.3f}/run, median {_s(med[s])} s" if x else f"{name}\nno LLM, median {_s(med[s])} s",
                    (x, med[s]), xytext=(8, dy), textcoords="offset points", fontsize=8.5, color=INK,
                    va="center" if dy == 0 else ("top" if dy < 0 else "bottom"))
    _zero_line(ax, vertical=False)
    top = max(cost.values(), default=0.1)
    ax.set_xlim(-top * 0.08, top * 1.75)
    ax.set_ylim(min(-1, med.min() - 2), med.max() + 2)
    ax.set_xlabel("LLM cost per run ($, GPT-6 Luna)")
    ax.set_ylabel("Median time vs real team (s)")
    ax.grid(color=GRID, lw=0.8, zorder=0)
    ax.set_title("Cost against median race time")
    return fig


def fig_ablation(runs: pd.DataFrame, tokens: dict[str, float]):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.0, 3.4), gridspec_kw={"width_ratios": [2.2, 1], "wspace": 0.08})
    color = SYSTEMS["multi_agent"][1]
    groups = [(f"{VERSIONS[v]}\n({(runs.version == v).sum()} runs)", runs.loc[runs.version == v, "dt"].to_numpy(), color)
              for v in VERSIONS]
    _dot_rows(ax, groups, "Race time vs the real team (s)  ·  negative = faster", np.random.default_rng(1))
    _zero_line(ax)
    ax.set_title("Multi-agent ablations: race time")
    vals = [tokens.get(v, np.nan) / 1e6 for v in VERSIONS]
    bx.barh(range(len(vals)), vals, color=color, height=0.5)
    for i, v in enumerate(vals):
        bx.text(v, i, f" {v:.1f}M", va="center", fontsize=9, color=INK)
    bx.set_ylim(len(vals) - 0.5, -0.6)
    bx.set_yticks([])
    bx.spines["left"].set_visible(False)
    bx.set_xlim(0, max(vals) * 1.35)
    bx.set_xlabel("Tokens, all 9 pairs (millions)")
    bx.set_title("Tokens")
    bx.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    bx.set_axisbelow(True)
    fig.text(0.01, -0.12, "Earlier agents and simulator, seed 0 only; Marina Bay HAD left out of the times "
             "(docs/ablation-results.md). Indications, not significance.", fontsize=8.5, color=MUTED)
    return fig


def make_all(runs_path=RUNS, out=OUT, results_md=RESULTS_MD, ablation_md=ABLATION_MD) -> list[Path]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_runs(runs_path)
    figs = {"time_vs_real": fig_time_vs_real(df, same_rules_note(Path(runs_path).with_name(SAME_RULES.name))), "places": fig_places(df), "race_heatmap": fig_race_heatmap(df),
            "paired": fig_paired(df)}
    if Path(results_md).exists():
        figs["cost"] = fig_cost(df, load_cost(results_md))
    if Path(ablation_md).exists():
        figs["ablation"] = fig_ablation(*load_ablation(ablation_md))
    written = []
    for name, fig in figs.items():
        for ext in ("png", "pdf"):
            path = out / f"{name}.{ext}"
            fig.savefig(path, dpi=200 if ext == "png" else None, facecolor="white",
                        metadata={"CreationDate": None} if ext == "pdf" else None)
            written.append(path)
        plt.close(fig)
    return written


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", default=str(RUNS), help="runs.jsonl from eval.run")
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--results-md", default=str(RESULTS_MD), help="for the Cost table")
    p.add_argument("--ablation-md", default=str(ABLATION_MD))
    a = p.parse_args()
    for path in make_all(a.runs, a.out, a.results_md, a.ablation_md):
        print(path)


if __name__ == "__main__":
    main()
