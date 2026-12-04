"""PitWall replay viewer (docs/PLAN.md, "Replay viewer").

    streamlit run viz/app.py                  # reads logs/
    streamlit run viz/app.py -- --logs other/ # another log directory

Reads logs/*.jsonl only: no agent or LLM calls, no race data. Make a log with eval.replay or
eval.run, e.g. `python -m eval.run --race 2026_budapest --driver LEC --system multi_agent`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from viz.logs import Run, RunInfo, list_runs, load_run  # noqa: E402

COMPOUND = {"SOFT": "#e10600", "MEDIUM": "#e8b500", "HARD": "#c9ced8",
            "INTERMEDIATE": "#43b02a", "WET": "#0067ad", "UNKNOWN": "#8a92a1"}
STATUS = {"SC": ("#e8b500", "SC"), "VSC": ("#f5d76e", "VSC"), "RED": ("#e10600", "Red flag")}
EGO = "#7b3fe4"
BOX = "#d9480f"


def _args():
    p = argparse.ArgumentParser()
    p.add_argument("--logs", default="logs")
    return p.parse_known_args()[0]


@st.cache_data(show_spinner=False)
def _runs(log_dir: str, stamp: float) -> list[RunInfo]:      # stamp: re-read when a log changes
    return list_runs(log_dir)


@st.cache_data(show_spinner=False)
def _run(path: str, stamp: float) -> Run:
    return load_run(path)


def _stamp(path: Path) -> float:
    return max((f.stat().st_mtime for f in path.glob("*.jsonl")), default=0.0) if path.is_dir() else path.stat().st_mtime


def get_run(info: RunInfo) -> Run:
    return _run(str(info.path), _stamp(info.path))


# ---------- pieces ----------

def status_bands(fig: go.Figure, run: Run) -> None:
    """Shade SC / VSC / red laps."""
    laps = run.laps
    start = None
    for i, lap in enumerate(laps + [None]):
        s = run.track_status(lap) if lap is not None else None
        prev = run.track_status(laps[i - 1]) if i > 0 else None
        if start is not None and s != prev:
            color, name = STATUS[prev]
            fig.add_vrect(x0=start - 0.5, x1=laps[i - 1] + 0.5, fillcolor=color, opacity=0.18, line_width=0,
                          annotation_text=name, annotation_position="top left", annotation_font_size=10)
            start = None
        if s in STATUS and start is None:
            start = lap


def strategy_timeline(rows: list[tuple[str, Run]], lap: int, total: int) -> go.Figure:
    fig = go.Figure()
    seen = set()
    for name, run in rows:
        for first, last, comp in run.stints():
            fig.add_trace(go.Bar(
                y=[name], x=[last - first + 1], base=[first - 0.5], orientation="h",
                marker=dict(color=COMPOUND.get(comp, COMPOUND["UNKNOWN"]), line=dict(color="#555", width=1)),
                name=comp.title(), legendgroup=comp, showlegend=comp not in seen,
                hovertemplate=f"{name}<br>{comp.title()}: laps {first}–{last}<extra></extra>"))
            seen.add(comp)
    fig.add_vline(x=lap, line=dict(color=EGO, width=2, dash="dot"))
    fig.update_layout(barmode="overlay", height=90 + 45 * len(rows), margin=dict(l=10, r=10, t=10, b=30),
                      xaxis=dict(title="lap", range=[0.5, total + 0.5]), yaxis=dict(autorange="reversed"),
                      legend=dict(orientation="h", y=-0.35))
    return fig


def gap_chart(run: Run, lap: int) -> go.Figure:
    g = pd.DataFrame(run.gaps())
    fig = go.Figure()
    if g.empty:
        return fig
    for col, label, color in (("gap_ahead", "to car ahead", EGO), ("gap_behind", "to car behind", "#1f8a4c")):
        other = "ahead" if col == "gap_ahead" else "behind"
        fig.add_trace(go.Scatter(x=g["lap"], y=g[col], mode="lines", name=label, line=dict(color=color),
                                 customdata=g[other], hovertemplate="lap %{x}: %{y:.1f} s %{customdata}<extra>"
                                 + label + "</extra>"))
    for p in run.pit_laps():
        fig.add_vline(x=p, line=dict(color=BOX, width=1.5), annotation_text="box", annotation_font_size=10)
    status_bands(fig, run)
    fig.add_vline(x=lap, line=dict(color=EGO, width=2, dash="dot"))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=30), xaxis_title="lap", yaxis_title="seconds",
                      yaxis=dict(range=[0, min(30, float(pd.concat([g.gap_ahead, g.gap_behind]).max() or 10) + 1)]),
                      legend=dict(orientation="h", y=1.12))
    return fig


def race_order(run: Run, lap: int) -> None:
    rows = []
    for d in sorted(run.order(lap), key=lambda d: (d.get("retired", False), d.get("position") or 99)):
        gap = d.get("gap_to_leader")
        rows.append({"P": d.get("position"), "Driver": d["driver"],
                     "Gap": "OUT" if d.get("retired") else ("Leader" if gap == 0 else (f"+{gap:.1f}" if gap is not None else "")),
                     "Tyre": (d.get("compound") or "").title(), "Age": d.get("tyre_age"), "Stops": d.get("pit_stops")})
    df = pd.DataFrame(rows)
    if df.empty:
        st.info("No race order logged for this lap.")
        return

    def style(row):
        base = f"background-color: {EGO}26; font-weight: 600" if row["Driver"] == run.ego else ""
        return [base] * len(row)

    def tyre(v):
        c = COMPOUND.get(str(v).upper())
        return f"color: {c}; font-weight: 700" if c else ""

    st.dataframe(df.style.apply(style, axis=1).map(tyre, subset=["Tyre"]), hide_index=True,
                 width="stretch", height=min(740, 36 + 35 * len(df)))


def _json(text) -> str:
    if isinstance(text, (dict, list)):
        return json.dumps(text, indent=1)[:4000]
    return str(text)[:4000]


SUMMARY_KEYS = ("summary", "reason", "belief_change", "verdict", "action", "compound", "keep_plan")


def show_message(content: str) -> None:
    """Agents answer in JSON: lead with the readable fields, the rest folded below."""
    from agents.briefing import first_json_object
    obj = first_json_object(content)
    if not isinstance(obj, dict):
        st.markdown(content)
        return
    lines = [f"**{k.replace('_', ' ')}:** {obj[k]}" for k in SUMMARY_KEYS if obj.get(k) not in (None, "", [])]
    st.markdown("  \n".join(lines) or "_(structured reply)_")
    rest = {k: v for k, v in obj.items() if k not in SUMMARY_KEYS}
    if rest:
        st.json(rest, expanded=False)


def agent_panel(run: Run, lap: int) -> None:
    events = run.events_at(lap)
    routes = [e for e in events if e["event"] == "route"]
    if routes:
        r = routes[-1]
        st.markdown("**Triggered by:** " + ("; ".join(r.get("triggers") or []) or "—"))
        st.markdown("**Agents called:** " + (" → ".join(r.get("agents") or []) or "none"))
    elif run.info.system.startswith("multi_agent") and not any(e["event"] == "agent_msg" for e in events):
        st.caption("No agents called this lap (nothing changed; Plan A stands).")

    tools_by_agent: dict[str, list[dict]] = {}
    for e in events:
        if e["event"] == "tool_call":
            tools_by_agent.setdefault(e.get("agent", "?"), []).append(e)
    msgs = [e for e in events if e["event"] == "agent_msg" and e.get("content")]
    for e in msgs:
        rnd = e.get("negotiation_round")
        title = f"{e.get('agent', '?')}" + (f" · send-back round {rnd}" if rnd and rnd > 1 else "")
        with st.expander(title, expanded=e.get("agent") == "Race Engineer"):
            show_message(e["content"])
    for agent, calls in tools_by_agent.items():
        with st.expander(f"{agent}: {len(calls)} tool call(s)"):
            for c in calls:
                st.markdown(f"`{c.get('tool')}({', '.join(f'{k}={v!r}' for k, v in (c.get('args') or {}).items() if k != 'code')})`")
                if (c.get("args") or {}).get("code"):
                    st.code(c["args"]["code"], language="python")
                st.code(_json(c.get("result")), language="json")
    for e in events:
        if e["event"] == "error":
            st.error(f"{e.get('agent', '?')}: {e.get('error')}")

    plan = run.plan_at(lap)
    if plan:
        new = plan.get("lap") == lap
        when = ("revised this lap" if plan.get("revised") else "committed this lap") if new else f"since lap {plan.get('lap')}"
        st.markdown(f"**Plan A** ({when})")
        # A stop taken drops out of Plan A without a new plan event: show only stops still ahead.
        stops = [s for s in plan.get("plan_a") or [] if s.get("lap", 0) >= lap]
        st.markdown(", ".join(f"box end of lap {s['lap']} → {s['compound'].title()}" for s in stops) or "no more stops")
        for c in plan.get("contingencies") or []:
            st.markdown(f"- {c}")
        if new and plan.get("reason"):
            st.caption(plan["reason"])

    for e in events:
        if e["event"] == "decision":
            if e.get("action") == "box":
                st.markdown(f"<div style='background:{BOX};color:white;padding:8px 12px;border-radius:6px'>"
                            f"<b>BOX</b> at the end of lap {lap + 1} → {str(e.get('compound') or '').title()}<br>"
                            f"<small>{e.get('reason', '')}</small></div>", unsafe_allow_html=True)
            else:
                st.success(f"**Stay out.** {e.get('reason', '')}")
    if not any(e["event"] == "decision" for e in events):
        st.caption("No decision this lap (in-lap/out-lap, or the race is over).")


def result_metrics(run: Run, ref: Run | None) -> None:
    r = run.info.result
    if not r:
        st.warning("This run has no final result (still running, or it crashed).")
        return
    c = st.columns(5)
    ref_r = ref.info.result if ref else None
    dpos = r["position"] - ref_r["position"] if ref_r else None
    dt = round(r["race_time"] - ref_r["race_time"], 1) if ref_r else None
    # A zero change gets a grey "±0", not a red up arrow.
    c[0].metric("Finish", f"P{r['position']}",
                delta=None if dpos is None else (f"±0 vs {ref.info.system}" if dpos == 0 else f"{dpos:+d} vs {ref.info.system}"),
                delta_color="off" if dpos == 0 else "inverse")
    c[1].metric("Race time", f"{r['race_time']:.1f} s",
                delta=None if dt is None else ("±0.0 s" if dt == 0 else f"{dt:+.1f} s"),
                delta_color="off" if dt == 0 else "inverse")
    c[2].metric("Stops (in-laps)", ", ".join(map(str, r["stops"])) or "none")
    c[3].metric("Penalty", f"{r.get('penalty_at_flag', 0):.0f} s")
    t = run.tokens()
    c[4].metric("LLM calls", t["calls"], help=f"{t['tokens_in']:,} tokens in, {t['tokens_out']:,} out")


def compare_view(a: Run, b: Run) -> None:
    ga, gb = pd.DataFrame(a.gaps()), pd.DataFrame(b.gaps())
    if ga.empty or gb.empty:
        st.info("Nothing to compare.")
        return
    for col, title, rev in (("position", "Position", True), ("gap_to_leader", "Gap to leader (s)", False)):
        fig = go.Figure()
        for run, g, color in ((a, ga, EGO), (b, gb, "#8a92a1")):
            fig.add_trace(go.Scatter(x=g["lap"], y=g[col], name=run.info.system, line=dict(color=color, shape="hv" if rev else "linear")))
            for p in run.pit_laps():
                fig.add_vline(x=p, line=dict(color=color, width=1, dash="dash"))
        status_bands(fig, a)
        fig.update_layout(title=title, height=280, margin=dict(l=10, r=10, t=40, b=30), xaxis_title="lap",
                          yaxis=dict(autorange="reversed") if rev else {}, legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig, width="stretch")
    da = {n: e for n in a.events for e in a.events_at(n, "decision") if e.get("action") == "box"}
    db = {n: e for n in b.events for e in b.events_at(n, "decision") if e.get("action") == "box"}
    rows = [{"Decided on lap": n, a.info.system: (f"box → {da[n].get('compound')}" if n in da else ""),
             b.info.system: (f"box → {db[n].get('compound')}" if n in db else "")} for n in sorted(set(da) | set(db))]
    if rows:
        st.markdown("**Box calls**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


# ---------- page ----------

def main() -> None:
    st.set_page_config(page_title="PitWall replay", page_icon="🏁", layout="wide")
    log_dir = Path(_args().logs)
    runs = _runs(str(log_dir), _stamp(log_dir)) if log_dir.is_dir() else []
    if not runs:
        st.title("PitWall replay")
        st.info(f"No replay logs in `{log_dir}/`. Make one with e.g.\n\n"
                "`python -m eval.run --race 2026_budapest --driver LEC --system rule_based`")
        return

    with st.sidebar:
        st.header("Run")
        races = sorted({r.race_id for r in runs})
        race = st.selectbox("Race", races, format_func=lambda r: r.replace("_", " ").title())
        drivers = sorted({r.driver for r in runs if r.race_id == race})
        driver = st.selectbox("Driver", drivers)
        mine = [r for r in runs if r.race_id == race and r.driver == driver]
        prefer = next((i for i, r in enumerate(mine) if r.system.startswith("multi_agent")), 0)
        info = st.selectbox("System", mine, index=prefer, format_func=lambda r: r.label)
        others = [r for r in mine if r != info]
        ref_i = next((i for i, r in enumerate(others) if r.system == "real" and r.seed == info.seed), 0)
        ref_info = st.selectbox("Compare with", [None] + others, index=ref_i + 1 if others else 0,
                                format_func=lambda r: "nothing" if r is None else r.label)
        st.caption(f"{len(runs)} runs in `{log_dir}/`. Reads logs only: no LLM calls.")

    run = get_run(info)
    ref = get_run(ref_info) if ref_info else None
    total = max(run.laps)
    st.title(f"{race.replace('_', ' ').title()} · {driver} · {info.system}" + (f" · seed {info.seed}" if info.seed else ""))
    result_metrics(run, ref)

    if "lap" not in st.session_state or st.session_state.get("_run") != info.run_id:
        st.session_state["_run"], st.session_state["lap"] = info.run_id, min(run.laps)
    b1, b2, s, b3 = st.columns([1, 1, 12, 2])
    if b1.button("◀", width="stretch"):
        st.session_state["lap"] = max(min(run.laps), st.session_state["lap"] - 1)
    if b2.button("▶", width="stretch"):
        st.session_state["lap"] = min(total, st.session_state["lap"] + 1)
    nxt = [n for n in sorted(set(run.events) | set(run.decision_laps())) if n > st.session_state["lap"]
           and any(e["event"] in ("route", "plan") or (e["event"] == "decision" and e.get("action") == "box")
                   for e in run.events_at(n))]
    if b3.button("next event ⏭", width="stretch", disabled=not nxt):
        st.session_state["lap"] = nxt[0]
    lap = s.slider("Lap", min(run.laps), total, key="lap", label_visibility="collapsed")
    status = run.track_status(lap)
    me = run.ego_row(lap) or {}
    st.markdown(f"### End of lap {lap} / {total}"
                + (f" &nbsp; <span style='background:{STATUS[status][0]};padding:2px 8px;border-radius:4px;color:#000'>"
                   f"{STATUS[status][1]}</span>" if status in STATUS else "")
                + (f" &nbsp; {driver} P{me.get('position')} on {str(me.get('compound', '')).title()} ({me.get('tyre_age')} laps)"
                   if me else ""), unsafe_allow_html=True)

    tab_lap, tab_cmp = st.tabs(["Lap by lap", f"Compare with {ref.info.system}" if ref else "Compare"])
    with tab_lap:
        left, right = st.columns([5, 6])
        with left:
            st.subheader("Race order")
            race_order(run, lap)
        with right:
            st.subheader("Pit wall")
            agent_panel(run, lap)
        st.subheader("Strategy")
        rows = [(f"{info.system}", run)] + ([(f"{ref.info.system}", ref)] if ref else [])
        st.plotly_chart(strategy_timeline(rows, lap, total), width="stretch")
        st.subheader(f"{driver} gaps")
        st.plotly_chart(gap_chart(run, lap), width="stretch")
    with tab_cmp:
        if ref:
            compare_view(run, ref)
        else:
            st.info("Pick a run to compare with in the sidebar.")


main()
