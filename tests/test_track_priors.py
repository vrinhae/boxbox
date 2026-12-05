"""Starting numbers from last year's race at the same track (tools/track_priors.py)."""

from tools.strategy import PRIOR, fit_pace
from tools.track_priors import for_race

LAST_YEAR = {"monza": {"from": "2025_monza", "offset": {"MEDIUM": 0.0, "SOFT": -0.4, "HARD": 0.2},
                       "wear": {"SOFT": 0.1, "MEDIUM": 0.02, "HARD": 0.014}, "fuel": 0.05, "pit_loss": 24.5,
                       "laps_per_compound": {"SOFT": 10, "MEDIUM": 400, "HARD": 470}}}


def test_last_years_numbers_replace_the_generic_ones_where_it_saw_the_tyre():
    start, src = for_race("2026_monza", PRIOR, LAST_YEAR)
    assert src == "2025_monza"
    assert start["wear"]["HARD"] == 0.014 and start["offset"]["HARD"] == 0.2 and start["pit_loss"] == 24.5
    assert start["wear"]["SOFT"] == PRIOR["wear"]["SOFT"]          # 10 laps last year: not enough
    assert start["offset"]["SOFT"] == PRIOR["offset"]["SOFT"]


def test_a_new_track_or_the_same_season_keeps_the_generic_numbers():
    assert for_race("2026_madrid", PRIOR, LAST_YEAR) == (for_race("2026_madrid", PRIOR, {})[0], None)
    assert for_race("2025_monza", PRIOR, LAST_YEAR)[1] is None      # never a race's own numbers
    assert for_race("synthetic", PRIOR, LAST_YEAR)[1] is None


def test_monza_red_flag_now_fits_hards_to_the_flag():
    """Monza 2026, lap 3, red flag: generic numbers made softs plus a second stop look best (it cost
    NOR 35 s); last year's Monza says hards wear slowly, so hards to the flag."""
    from data.state import get_state
    from tools.strategy import best_plans
    snap = get_state("2026_monza", 3, "NOR")
    assert best_plans(snap, fit_pace(snap))[0][1] == [(4, "HARD")]
    assert best_plans(snap, fit_pace(snap, track_priors=False))[0][1][0] == (4, "SOFT")
