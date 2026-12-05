"""Report figures (eval/plots.py) build from the committed results and read the docs' tables right."""

from eval.plots import load_ablation, load_cost, load_runs, make_all


def test_every_figure_is_written(tmp_path):
    written = make_all(out=tmp_path)
    names = {p.stem for p in written}
    assert names == {"time_vs_real", "places", "race_heatmap", "paired", "cost", "ablation"}
    assert all(p.stat().st_size > 5000 for p in written)


def test_inputs_match_the_published_numbers():
    df = load_runs()
    assert len(df) == 4 * 63                                       # the real reference isn't plotted
    assert round(df[df.system == "multi_agent"].dt_vs_real_sim.median(), 2) == 1.54
    assert load_cost() == {"single_agent": 0.053, "multi_agent": 0.075}
    runs, tokens = load_ablation()
    assert len(runs) == 3 * 8 and set(runs.pair) >= {"Budapest LEC", "Monza NOR"}
    assert "Marina Bay HAD" not in " ".join(runs.pair)             # excluded row (italics)
    assert tokens == {"normal": 4.5e6, "fixed": 13.8e6, "code": 6.3e6}
    assert runs[(runs.pair == "Monza NOR") & (runs.version == "normal")].dt.item() == 28.5
