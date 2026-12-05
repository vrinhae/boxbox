"""PitWall replay viewer (docs/PLAN.md, "Replay viewer").

    streamlit run viz/app.py                  # reads logs/viewer/ (eval.fill_viewer writes there)
    streamlit run viz/app.py -- --logs other/ # another log directory

Showing a replay reads its log only: no agent or LLM calls, no race data. "Run a new replay" in
the sidebar starts `python -m eval.fill_viewer` in the background to make a missing one.
"""

from __future__ import annotations

import argparse
import html
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from viz.logs import Run, RunInfo, list_runs, load_run  # noqa: E402
from viz.page import page_data, render_page, system_name  # noqa: E402

COMPOUND = {"SOFT": "#e10600", "MEDIUM": "#e8b500", "HARD": "#c9ced8",
            "INTERMEDIATE": "#43b02a", "WET": "#0067ad", "UNKNOWN": "#8a92a1"}
STATUS = {"SC": ("#e8b500", "SC"), "VSC": ("#f5d76e", "VSC"), "RED": ("#e10600", "Red flag")}
BG, CARD, LINE, TEXT, MUTED = "#0e1015", "#171a21", "#262a33", "#e8eaed", "#8a92a1"
EGO = "#4aa3c7"
BOX = "#e10600"
GREEN = "#2ea043"
FONT = "Titillium Web, Segoe UI, sans-serif"

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Titillium+Web:wght@400;600;700&display=swap');
html, body, .stApp, .stMarkdown, [data-testid="stMetric"], button, input {font-family: 'Titillium Web', 'Segoe UI', sans-serif;}
.block-container {padding-top: 1.4rem; max-width: 1500px;}
footer, #MainMenu {visibility: hidden;}
.hero {border-left: 6px solid #e10600; padding: 4px 0 4px 16px; margin-bottom: 14px;}
.hero .kicker {color: #e10600; font-weight: 700; letter-spacing: .18em; font-size: .78rem;}
.hero .title {font-size: 2.3rem; font-weight: 700; line-height: 1.1; margin: 2px 0 8px;}
.chip {display: inline-block; padding: 2px 10px; margin-right: 6px; border-radius: 999px; border: 1px solid #262a33;
       background: #171a21; font-weight: 600; font-size: .85rem;}
.chip.ego {background: #4aa3c7; border-color: #4aa3c7; color: #0e1015;}
.sec {color: #8a92a1; font-weight: 700; letter-spacing: .14em; font-size: .78rem; margin: 18px 0 8px;
      border-bottom: 1px solid #262a33; padding-bottom: 4px;}
[data-testid="stMetric"] {background: #171a21; border: 1px solid #262a33; border-radius: 10px; padding: 10px 16px;}
[data-testid="stMetricLabel"] p {text-transform: uppercase; letter-spacing: .08em; font-size: .75rem; color: #8a92a1;}
[data-testid="stExpander"] details {background: #171a21; border: 1px solid #262a33; border-radius: 10px;}
.lapbar {display: flex; align-items: center; gap: 12px; flex-wrap: wrap; margin: 6px 0 4px;}
.lapno {font-size: 1.8rem; font-weight: 700;} .lapno .of {color: #8a92a1; font-size: 1.1rem;}
.tyre {display: inline-flex; align-items: center; justify-content: center; width: 22px; height: 22px; border-radius: 50%;
       border: 3px solid; font-weight: 700; font-size: .72rem; background: #0e1015; vertical-align: middle;}
.age {color: #8a92a1; margin-left: 6px; font-size: .85rem;}
table.tower {width: 100%; border-collapse: collapse; font-size: .95rem;}
table.tower th {color: #8a92a1; text-align: left; font-size: .72rem; letter-spacing: .1em; padding: 4px 8px;
                border-bottom: 1px solid #262a33;}
table.tower td {padding: 4px 8px; border-bottom: 1px solid #1d2028;}
table.tower td.pos {width: 34px; font-weight: 700; text-align: center; color: #8a92a1;}
table.tower td.drv {font-weight: 700; letter-spacing: .05em;}
table.tower td.gap {font-variant-numeric: tabular-nums; color: #c4c9d2;}
table.tower tr.ego td {background: rgba(74,163,199,.16);} table.tower tr.ego td.pos {color: #4aa3c7;}
table.tower tr.ego td:first-child {box-shadow: inset 4px 0 0 #4aa3c7;}
table.tower tr.out td {opacity: .4;}
.card {background: #171a21; border: 1px solid #262a33; border-radius: 10px; padding: 10px 14px; margin-bottom: 10px;}
.lbl {color: #8a92a1; font-weight: 700; letter-spacing: .1em; font-size: .72rem; text-transform: uppercase;}
.plan {font-size: 1.05rem; font-weight: 600; margin: 4px 0;} .plan .stop {margin-right: 14px; white-space: nowrap;}
.muted {color: #8a92a1; font-size: .85rem;}
.call {border-radius: 10px; padding: 12px 16px; margin-bottom: 10px; font-size: 1.15rem; font-weight: 700;}
.call.box {background: #e10600; color: #fff;} .call.stay {background: rgba(46,160,67,.15); border: 1px solid #2ea043; color: #7ee093;}
.call .why {font-size: .88rem; font-weight: 400; margin-top: 4px; color: inherit; opacity: .9;}
</style>"""


def race_name(race_id: str) -> str:
    year, _, name = race_id.partition("_")
    return f"{name.replace('_', ' ').title()} {year}"


def section(title: str) -> None:
    st.markdown(f"<div class='sec'>{title.upper()}</div>", unsafe_allow_html=True)


def tyre_badge(comp, age=None) -> str:
    comp = str(comp or "UNKNOWN").upper()
    c = COMPOUND.get(comp, COMPOUND["UNKNOWN"])
    letter = {"INTERMEDIATE": "I", "UNKNOWN": "?"}.get(comp, comp[:1])
    out = f"<span class='tyre' style='border-color:{c};color:{c}' title='{comp.title()}'>{letter}</span>"
    return out + (f"<span class='age'>{age} laps</span>" if age is not None else "")


def look(fig: go.Figure, **layout) -> go.Figure:
    """Dark, transparent plotly styling to match the page."""
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT, color=TEXT), **layout)
    fig.update_xaxes(gridcolor=LINE, zeroline=False, linecolor=LINE)
    fig.update_yaxes(gridcolor=LINE, zeroline=False, linecolor=LINE)
    return fig


def chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def _args():
    p = argparse.ArgumentParser()
    p.add_argument("--logs", default="logs/viewer")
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
                marker=dict(color=COMPOUND.get(comp, COMPOUND["UNKNOWN"]), line=dict(color=BG, width=3)),
                text=[comp[:1] if last - first >= 2 else ""], textposition="inside", insidetextanchor="middle",
                textfont=dict(color=BG, size=13), name=comp.title(), legendgroup=comp, showlegend=comp not in seen,
                hovertemplate=f"{name}<br>{comp.title()}: laps {first}–{last}<extra></extra>"))
            seen.add(comp)
    fig.add_vline(x=lap, line=dict(color=EGO, width=2, dash="dot"))
    return look(fig, barmode="overlay", height=90 + 45 * len(rows), margin=dict(l=10, r=10, t=10, b=30),
                xaxis=dict(title="lap", range=[0.5, total + 0.5]), yaxis=dict(autorange="reversed"),
                legend=dict(orientation="h", y=-0.35), bargap=0.35)


def gap_chart(run: Run, lap: int) -> go.Figure:
    g = pd.DataFrame(run.gaps())
    fig = go.Figure()
    if g.empty:
        return fig
    for col, label, color in (("gap_ahead", "to car ahead", EGO), ("gap_behind", "to car behind", GREEN)):
        other = "ahead" if col == "gap_ahead" else "behind"
        fig.add_trace(go.Scatter(x=g["lap"], y=g[col], mode="lines", name=label, line=dict(color=color),
                                 customdata=g[other], hovertemplate="lap %{x}: %{y:.1f} s %{customdata}<extra>"
                                 + label + "</extra>"))
    for p in run.pit_laps():
        fig.add_vline(x=p, line=dict(color=BOX, width=1.5), annotation_text="box", annotation_font_size=10)
    status_bands(fig, run)
    fig.add_vline(x=lap, line=dict(color=EGO, width=2, dash="dot"))
    return look(fig, height=300, margin=dict(l=10, r=10, t=20, b=30), xaxis_title="lap", yaxis_title="seconds",
                yaxis=dict(range=[0, min(30, float(pd.concat([g.gap_ahead, g.gap_behind]).max() or 10) + 1)]),
                legend=dict(orientation="h", y=1.12))


def race_order(run: Run, lap: int) -> None:
    """A timing tower: place, driver, gap to the leader, tyre and age, stops."""
    rows = []
    for d in sorted(run.order(lap), key=lambda d: (d.get("retired", False), d.get("position") or 99)):
        gap = d.get("gap_to_leader")
        gap_s = "OUT" if d.get("retired") else ("Leader" if gap == 0 else (f"+{gap:.1f}" if gap is not None else ""))
        cls = " ".join(c for c in ("ego" if d["driver"] == run.ego else "", "out" if d.get("retired") else "") if c)
        rows.append(f"<tr class='{cls}'><td class='pos'>{d.get('position') or ''}</td><td class='drv'>{d['driver']}</td>"
                    f"<td class='gap'>{gap_s}</td><td>{tyre_badge(d.get('compound'), d.get('tyre_age'))}</td>"
                    f"<td>{d.get('pit_stops') or 0}</td></tr>")
    if not rows:
        st.info("No race order logged for this lap.")
        return
    st.markdown("<table class='tower'><thead><tr><th></th><th>DRIVER</th><th>GAP</th><th>TYRE</th><th>STOPS</th>"
                "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>", unsafe_allow_html=True)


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


def final_call(run: Run, lap: int) -> None:
    for e in run.events_at(lap):
        if e["event"] != "decision":
            continue
        why = html.escape(str(e.get("reason") or ""))
        if e.get("action") == "box":
            st.markdown(f"<div class='call box'>BOX BOX &nbsp;·&nbsp; end of lap {lap + 1} → "
                        f"{tyre_badge(e.get('compound'))} {str(e.get('compound') or '').title()}"
                        f"<div class='why'>{why}</div></div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='call stay'>STAY OUT<div class='why'>{why}</div></div>", unsafe_allow_html=True)
    if not any(e["event"] == "decision" for e in run.events_at(lap)):
        st.caption("No decision this lap (in-lap/out-lap, or the race is over).")


def agent_panel(run: Run, lap: int) -> None:
    final_call(run, lap)

    plan = run.plan_at(lap)
    if plan:
        new = plan.get("lap") == lap
        when = ("revised this lap" if plan.get("revised") else "committed this lap") if new else f"since lap {plan.get('lap')}"
        # A stop taken drops out of Plan A without a new plan event: show only stops still ahead.
        stops = [s for s in plan.get("plan_a") or [] if s.get("lap", 0) >= lap]
        stops_html = "".join(f"<span class='stop'>Lap {s['lap']} → {tyre_badge(s.get('compound'))}</span>" for s in stops) \
            or "no more stops"
        conts = "".join(f"<div class='muted'>• {html.escape(str(c))}</div>" for c in plan.get("contingencies") or [])
        reason = f"<div class='muted' style='margin-top:6px'><i>{html.escape(str(plan['reason']))}</i></div>" \
            if new and plan.get("reason") else ""
        st.markdown(f"<div class='card'><div class='lbl'>Plan A · {when}</div><div class='plan'>{stops_html}</div>"
                    f"{conts}{reason}</div>", unsafe_allow_html=True)

    events = run.events_at(lap)
    routes = [e for e in events if e["event"] == "route"]
    if routes:
        r = routes[-1]
        trig = html.escape("; ".join(r.get("triggers") or []) or "—")
        agents = " ".join(f"<span class='chip'>{html.escape(a)}</span>" for a in r.get("agents") or []) or "none"
        st.markdown(f"<div class='card'><div class='lbl'>Triggered by</div><div>{trig}</div>"
                    f"<div class='lbl' style='margin-top:8px'>Agents called</div><div>{agents}</div></div>",
                    unsafe_allow_html=True)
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
        with st.expander(f"{agent} · {len(calls)} tool call(s)"):
            for c in calls:
                st.markdown(f"`{c.get('tool')}({', '.join(f'{k}={v!r}' for k, v in (c.get('args') or {}).items() if k != 'code')})`")
                if (c.get("args") or {}).get("code"):
                    st.code(c["args"]["code"], language="python")
                st.code(_json(c.get("result")), language="json")
    for e in events:
        if e["event"] == "error":
            st.error(f"{e.get('agent', '?')}: {e.get('error')}")


def result_metrics(run: Run, ref: Run | None) -> None:
    r = run.info.result
    if not r:
        st.warning("This run has no final result (still running, or it crashed).")
        return
    c = st.columns(5)
    if r.get("retired_on_lap"):          # a driver who retired in the real race: nothing to score
        c[0].metric("Finish", f"DNF lap {r['retired_on_lap']}")
        c[1].metric("Stops (in-laps)", ", ".join(map(str, r["stops"])) or "none")
        t = run.tokens()
        c[2].metric("LLM calls", t["calls"], help=f"{t['tokens_in']:,} tokens in, {t['tokens_out']:,} out")
        return
    ref_r = ref.info.result if ref and ref.info.result and ref.info.result.get("position") else None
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
        for run, g, color in ((a, ga, EGO), (b, gb, MUTED)):
            fig.add_trace(go.Scatter(x=g["lap"], y=g[col], name=run.info.system, line=dict(color=color, shape="hv" if rev else "linear")))
            for p in run.pit_laps():
                fig.add_vline(x=p, line=dict(color=color, width=1, dash="dash"))
        status_bands(fig, a)
        section(title)
        chart(look(fig, height=280, margin=dict(l=10, r=10, t=10, b=30), xaxis_title="lap",
                   yaxis=dict(autorange="reversed") if rev else {}, legend=dict(orientation="h", y=1.15)))
    da = {n: e for n in a.events for e in a.events_at(n, "decision") if e.get("action") == "box"}
    db = {n: e for n in b.events for e in b.events_at(n, "decision") if e.get("action") == "box"}
    rows = [{"Decided on lap": n, a.info.system: (f"box → {da[n].get('compound')}" if n in da else ""),
             b.info.system: (f"box → {db[n].get('compound')}" if n in db else "")} for n in sorted(set(da) | set(db))]
    if rows:
        section("Box calls")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


# ---------- page ----------

def technical(run: Run, ref: Run | None, info: RunInfo, driver: str) -> None:
    """The raw view for us: every agent reply as logged, tool calls with inputs and results, compare charts."""
    result_metrics(run, ref)
    total = max(run.laps)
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
    bar = [f"<span class='lapno'>LAP {lap}<span class='of'> / {total}</span></span>"]
    if status in STATUS:
        bar.append(f"<span class='chip' style='background:{STATUS[status][0]};border-color:{STATUS[status][0]};"
                   f"color:#000'>{STATUS[status][1]}</span>")
    if me:
        bar.append(f"<span class='chip ego'>{driver} P{me.get('position')}</span>{tyre_badge(me.get('compound'), me.get('tyre_age'))}")
    st.markdown(f"<div class='lapbar'>{''.join(bar)}</div>", unsafe_allow_html=True)
    left, right = st.columns([5, 6])
    with left:
        section("Race order")
        race_order(run, lap)
    with right:
        section("Pit wall (raw)")
        agent_panel(run, lap)
    section("Strategy")
    rows = [(f"{info.system}", run)] + ([(f"{ref.info.system}", ref)] if ref else [])
    chart(strategy_timeline(rows, lap, total))
    section(f"{driver} gaps")
    chart(gap_chart(run, lap))
    if ref:
        section(f"Compare with {ref.info.system}")
        compare_view(run, ref)


def _label(r: RunInfo | None) -> str:
    if r is None:
        return "nothing"
    res = r.result
    tail = (f" · DNF lap {res['retired_on_lap']}" if res and res.get("retired_on_lap")
            else f" · P{res['position']}" if res else " · unfinished")
    return system_name(r.system) + (f" · run {r.seed + 1}" if r.seed or r.system != "real" else "") + tail


ROOT = Path(__file__).resolve().parents[1]
JOBS = "_jobs"


@st.cache_data(show_spinner=False)
def _race_drivers(race_id: str) -> list[tuple[str, int | None]]:
    from eval.fill_viewer import drivers_for
    return drivers_for(race_id, ROOT / "data" / "races")


def _progress(path: Path) -> tuple[int, bool]:
    """(last lap logged, finished) for a run's log."""
    lap, done = 0, False
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("event") == "lap_state":
                lap, done = max(lap, int(e.get("lap", 0))), done or bool(e.get("final"))
    return lap, done


def run_new(log_dir: Path) -> None:
    """Start a replay that isn't in the logs yet (eval.fill_viewer in the background) and show its progress."""
    from eval.replay import SYSTEMS, run_id_for
    with st.sidebar.expander("Run a new replay"):
        races = sorted(p.name for p in (ROOT / "data" / "races").iterdir() if (p / "results.parquet").exists())
        race = st.selectbox("Race", races, format_func=race_name, key="new_race")
        retired = dict(_race_drivers(race))         # driver -> lap they retired on, or None
        driver = st.selectbox("Driver", list(retired), key="new_driver",
                              format_func=lambda d: d + (f" (retired lap {retired[d]})" if retired[d] else ""))
        system = st.selectbox("Who makes the pit calls", sorted(SYSTEMS), format_func=system_name, key="new_system")
        st.caption("The AI systems need an OpenRouter key (`PITWALL_MODEL` picks the model), cost a few cents and "
                   "take about 10 minutes. The others are free and take under a minute.")
        jobs = st.session_state.setdefault(JOBS, [])
        if st.button("Run it", width="stretch"):
            out = open(log_dir / f"_{run_id_for(race, driver, system)}.out", "w")
            subprocess.Popen([sys.executable, "-m", "eval.fill_viewer", race, "--driver", driver, "--systems", system,
                              "--log-dir", str(log_dir)], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                             start_new_session=True)
            jobs.append(run_id_for(race, driver, system))
        for run_id in jobs:
            lap, done = _progress(log_dir / f"{run_id}.jsonl")
            st.caption(f"{'✅' if done else '⏳'} {run_id}: " + ("done, pick it above" if done else f"lap {lap}"))
        if jobs:
            st.button("Refresh", width="stretch")


def main() -> None:
    st.set_page_config(page_title="PitWall replay", page_icon="🏁", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    log_dir = Path(_args().logs)
    runs = _runs(str(log_dir), _stamp(log_dir)) if log_dir.is_dir() else []
    if not runs:
        st.title("PitWall replay")
        st.info(f"No replays in `{log_dir}/` yet. Start one from **Run a new replay** in the sidebar, or fill a "
                "whole race with\n\n`python -m eval.fill_viewer 2026_budapest`")
        log_dir.mkdir(parents=True, exist_ok=True)
        run_new(log_dir)
        return

    with st.sidebar:
        st.markdown("<div class='hero'><div class='kicker'>PITWALL</div><div class='title' style='font-size:1.5rem'>"
                    "Replay viewer</div></div>", unsafe_allow_html=True)
        st.caption("Pick a race and a driver. The AI only controls that driver's pit stops; every other car "
                   "drives its real race.")
        races = sorted({r.race_id for r in runs})
        race = st.selectbox("Race", races, format_func=race_name)
        drivers = sorted({r.driver for r in runs if r.race_id == race})
        driver = st.selectbox("Driver", drivers)
        mine = [r for r in runs if r.race_id == race and r.driver == driver]
        prefer = next((i for i, r in enumerate(mine) if r.system.startswith("multi_agent")), 0)
        info = st.selectbox("Who makes the pit calls", mine, index=prefer, format_func=_label,
                            help="Each AI system ran each race 3 times (run 1-3), since the simulator adds random noise.")
        others = [r for r in mine if r != info]
        ref_i = next((i for i, r in enumerate(others) if r.system == "real" and r.seed == info.seed), 0)
        ref_info = st.selectbox("Compare with", [None] + others, index=ref_i + 1 if others else 0, format_func=_label)
        st.caption(f"{len(runs)} replays in `{log_dir}/`. This only reads saved replays: no AI is called.")
    run_new(log_dir)

    run = get_run(info)
    ref = get_run(ref_info) if ref_info else None
    tab_replay, tab_tech = st.tabs(["Replay", "Technical details"])
    with tab_replay:
        # The page escapes every logged string (agent text included) before showing it.
        st.iframe(render_page(page_data(run, ref)), height="content")
    with tab_tech:
        technical(run, ref, info, driver)


main()
