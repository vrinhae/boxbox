"""Optimiser baseline (#30): search over plans with the agents' own model, no LLM."""

from baselines.optimiser import Optimiser
from data.state import get_state
from eval.replay import load_system, replay
from tools.strategy import best_plans


def test_boxes_only_when_the_best_plan_stops_next_lap():
    opt = Optimiser()
    for lap in (5, 15, 25, 35, 45):
        snap = get_state("2026_budapest", lap, "LEC")
        d = opt.decide(snap)
        _, plan = best_plans(snap, top=1)[0]
        assert d.box == bool(plan and plan[0][0] == lap + 1), lap
        if d.box:
            assert d.compound == plan[0][1]
        assert d.reason.startswith("best plan")


def test_full_replay_is_legal_and_deterministic(tmp_path):
    runs = [replay("2026_budapest", "VER", load_system("optimiser"), log_dir=tmp_path) for _ in range(2)]
    assert runs[0] == runs[1]
    assert 1 <= len(runs[0]["stops"]) <= 3
    assert len(set(runs[0]["compounds"])) >= 2      # two-compound rule met
    assert runs[0]["penalty_at_flag"] == 0
    assert runs[0]["position"] >= 1
