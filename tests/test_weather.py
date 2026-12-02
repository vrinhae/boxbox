"""Weather in the snapshot: sliced by time like race control, one reading per lap, in the briefing."""

import numpy as np
import pandas as pd
import pytest

from agents.briefing import briefing, weather_line
from data.schema import WeatherReading
from eval.replay import replay
from eval.snapshot import build_snapshot
from sim.model import fit_race_model
from sim.simulate import RaceSim
from tests.fixtures.fake_snapshot import fake_snapshot
from tests.fixtures.synthetic_race import synthetic_race
from tools.sandbox import run_python

RC_COLS = ["lap", "time", "category", "flag", "scope", "sector", "driver", "message"]


def field_and_weather(laps_done=9, cooling=0.5):
    laps, meta = synthetic_race()
    sim = RaceSim(fit_race_model(laps, meta), laps, "DDD", reactive_rivals=False)
    for _ in range(laps_done):
        sim.step()
    field = sim.field_laps()
    end = field.lap_end.max() + 300
    t = np.arange(-120.0, end, 60.0)                  # one reading a minute, from before the start
    weather = pd.DataFrame({"time": t, "air_temp": 30.0, "track_temp": 50.0 - cooling * t / 60,
                            "humidity": 40.0, "rainfall": False})
    return field, weather, meta


def test_weather_is_sliced_by_time_and_one_reading_per_lap():
    field, weather, meta = field_and_weather()
    now = field[(field.driver == "DDD") & (field.lap == 10)].lap_end.iloc[0]
    snap = build_snapshot(field, pd.DataFrame(columns=RC_COLS), meta, 10, "DDD", weather)
    assert [w.lap for w in snap.weather] == list(range(1, 11))
    start = field[(field.driver == "DDD") & (field.lap == 9)].lap_end.iloc[0]
    during = weather[(weather.time > start) & (weather.time <= now)].track_temp   # nothing after the line
    assert snap.weather[-1].track_temp == round(float(during.mean()), 1)
    assert snap.weather[0].track_temp > snap.weather[-1].track_temp     # the track is cooling


def test_snapshot_rejects_weather_from_the_future():
    snap = fake_snapshot(5)
    with pytest.raises(ValueError, match="lookahead"):
        type(snap)(**{**snap.__dict__, "weather": (WeatherReading(lap=6, air_temp=30, track_temp=45),)})


def test_briefing_gives_temperature_and_trend():
    field, weather, meta = field_and_weather(laps_done=19, cooling=0.5)
    snap = build_snapshot(field, pd.DataFrame(columns=RC_COLS), meta, 20, "DDD", weather)
    line = weather_line(snap)
    assert line.startswith("Weather: track ") and "down" in line and "since lap 10" in line and "dry" in line
    assert line in briefing(snap)


def test_no_weather_file_means_no_weather_line():
    snap = fake_snapshot(5)
    assert snap.weather == () and "Weather" not in briefing(snap)


def test_replay_passes_weather_to_systems(tmp_path):
    field, weather, meta = field_and_weather()
    laps, _ = synthetic_race()
    seen = []

    class Look:
        name = "look"

        def decide(self, snap):
            from eval.decision import Decision
            seen.append(len(snap.weather))
            return Decision()

    replay("synthetic", "DDD", Look(), data=(laps, pd.DataFrame(columns=RC_COLS), meta), weather=weather,
           log_dir=tmp_path, reactive_rivals=False)
    assert seen[:3] == [1, 2, 3]


def test_sandbox_code_sees_weather():
    field, weather, meta = field_and_weather()
    snap = build_snapshot(field, pd.DataFrame(columns=RC_COLS), meta, 10, "DDD", weather)
    r = run_python(snap, "result = [len(weather), round(float(weather.track_temp.iloc[-1]), 1)]")
    assert r["result"] == [10, snap.weather[-1].track_temp]
