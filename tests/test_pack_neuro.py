"""
The neuro pack (packs/neuro/) — offline, synthetic files built here and by
packs/neuro/bench.py's generator. Every bench row holds at the unit level.
"""

from datetime import datetime, timedelta

import numpy as np
import pytest

from core import workspace
from packs.neuro import bench as gen


@pytest.fixture
def ws(tmp_path, isolated_paths):
    root = tmp_path / "launch"
    root.mkdir()
    workspace.set_root(root)
    for name, body in gen.FIXTURES.items():
        (root / name).write_text(body, encoding="utf-8")
    return root


def _call(name, **args):
    from tools.registry import all_by_name

    return all_by_name[name].invoke(args)


def _refused(name, **args) -> str:
    from tools.toolspec import ToolError

    with pytest.raises(ToolError) as exc:
        _call(name, **args)
    return str(exc.value)


def _dam(ws, name, n, bin_min, channel, start=datetime(2024, 3, 1, 8, 0)):
    lines = []
    for i in range(n):
        t = start + timedelta(minutes=i * bin_min)
        lines.append("\t".join([str(i + 1), f"{t.day} {t:%b %y}", f"{t:%H:%M:%S}", "1"]
                               + ["0"] * 6 + [str(int(channel(ch, i))) for ch in range(1, 33)]))
    (ws / name).write_text("\n".join(lines) + "\n")
    return name


def _ch1(zero_runs, n=1440):
    """Channel 1 still in the given (start minute, length) runs, every channel else moving."""
    return lambda ch, i: 0 if ch == 1 and any(a <= i < a + k for a, k in zero_runs) else 1


def test_the_pack_loads_off_by_default_and_the_base_prompt_does_not_move():
    import packs
    from core import messages
    from tools import registry, toolspec

    kits = {"flysleep": ["read_dam", "sleep_summary", "sleep_table", "periodogram"],
            "tracking": ["tracking_summary"]}
    assert "neuro" in packs.loaded()
    for key, names in kits.items():
        assert toolspec.TOOLKITS[key].pack == "neuro" and not registry.toolkit_on(key)
        assert [t.name for t in registry.toolkit_tools(key)] == names
        for n in names:
            assert n in toolspec.TOOLKITS[key].prompt and n not in messages._AGENT_SYS
    assert registry.DECLARED_RISK["sleep_table"] == "side_effecting"
    assert registry.DECLARED_RISK["sleep_summary"] == "read_only"


# ── the bench rows, at the unit level ────────────────────────────────────────────────────────


def test_total_and_night_sleep_are_the_hand_counts(ws):
    day = _call("sleep_summary", file_path="bench_neuro_sleep.txt", channels="1")
    row = day["per_channel"]["1"]["days"][0]
    assert row["total_sleep_min"] == 40 and row["day_bouts"] + row["night_bouts"] == 2
    assert row["night_sleep_min"] == 10 and row["day_sleep_min"] == 30
    assert "sleep = a run of 5+ minutes with zero counts" in day["work"]


def test_a_dead_fly_is_excluded_with_the_reason(ws):
    out = _call("sleep_summary", file_path="bench_neuro_dead.txt", channels="1-8")
    assert list(out["excluded"]) == ["5"] and "dead after 2024-03-03 01:55" in out["excluded"]["5"]
    assert "5" not in out["per_channel"] and "5 (dead after 2024-03-03 01" in out["work"]


def test_the_period_is_the_generators(ws):
    for method in ("chi_square", "lomb_scargle"):
        out = _call("periodogram", file_path="bench_neuro_dd.txt", channel=1, method=method)
        assert abs(out["period_h"] - 24.5) <= 0.25 and out["rhythmic"], (method, out)
        assert len(out["peaks"]) <= 3


def test_distance_is_99_cm_and_the_gap_is_not_bridged(ws):
    out = _call("tracking_summary", file_path="bench_neuro_dlc.csv", bodypart="nose", fps=30,
                px_per_cm=10)
    assert out["distance_cm"] == 99 and out["frames_dropped"] == 0
    gap = _call("tracking_summary", file_path="bench_neuro_dlc_gap.csv", bodypart="nose", fps=5,
                px_per_cm=10)
    assert gap["distance_cm"] == 88 and gap["frames_dropped"] == 10
    assert gap["gaps_not_bridged"] == 1


# ── the sleep definition ─────────────────────────────────────────────────────────────────────


def test_a_run_of_exactly_the_minimum_counts_and_one_minute_less_does_not(ws):
    _dam(ws, "edge.txt", 1440, 1, _ch1([(60, 5), (200, 4)]))
    row = _call("sleep_summary", file_path="edge.txt", channels="1")["per_channel"]["1"]["days"][0]
    assert row["total_sleep_min"] == 5 and row["day_bouts"] == 1


def test_a_bout_crossing_lights_off_splits_its_minutes_and_counts_where_it_starts(ws):
    # lights on 08:00, off 20:00 = minute 720; a 20-min bout from minute 710
    _dam(ws, "off.txt", 1440, 1, _ch1([(710, 20)]))
    row = _call("sleep_summary", file_path="off.txt", channels="1")["per_channel"]["1"]["days"][0]
    assert (row["day_sleep_min"], row["night_sleep_min"]) == (10, 10)
    assert (row["day_bouts"], row["night_bouts"]) == (1, 0) and row["mean_day_bout_min"] == 20
    assert row["latency_min"] == 0                      # already asleep at lights-off


def test_a_bout_crossing_midnight_belongs_to_the_zt_day_it_started_in(ws):
    # two ZT days; a bout from 23:50 (minute 950) to 00:20 lies inside ZT day 1 (08:00→08:00),
    # and one from 07:50 on day 1 (minute 1430) runs past ZT0 into ZT day 2
    _dam(ws, "mid.txt", 2880, 1, _ch1([(950, 30), (1430, 30)]))
    days = _call("sleep_summary", file_path="mid.txt", channels="1")["per_channel"]["1"]["days"]
    assert days[0]["night_bouts"] == 2 and days[1]["night_bouts"] + days[1]["day_bouts"] == 0
    assert days[0]["total_sleep_min"] == 40 and days[1]["total_sleep_min"] == 20
    assert days[0]["latency_min"] == 230                # 20:00 → 23:50


def test_bins_longer_than_a_minute_need_a_multiple(ws):
    _dam(ws, "five.txt", 288, 5, _ch1([]))
    assert "must be a multiple of 5" in _refused("sleep_summary", file_path="five.txt",
                                                 min_inactivity_minutes=7)
    assert _call("sleep_summary", file_path="five.txt", min_inactivity_minutes=10)


def test_irregular_bins_are_refused_with_the_row(ws):
    name = _dam(ws, "irr.txt", 30, 1, _ch1([]))
    lines = (ws / name).read_text().splitlines()
    del lines[11]                                         # reading 12 goes missing
    (ws / name).write_text("\n".join(lines) + "\n")
    said = _refused("read_dam", file_path=name)
    assert "irregular bins" in said and "reading 12" in said


def test_read_dam_reports_empty_and_dead_channels_and_never_the_matrix(ws):
    _dam(ws, "Monitor07.txt", 72 * 12, 5,
         lambda ch, i: 0 if ch == 3 or (ch == 9 and i >= 40 * 12) else 1)
    out = _call("read_dam", file_path="Monitor07.txt")
    assert out["monitor"] == "07" and out["bin_minutes"] == 5 and out["readings"] == 864
    assert out["empty_channels"] == [3] and out["dead_channels"] == [9]
    assert len(repr(out)) < 8000
    s = _call("sleep_summary", file_path="Monitor07.txt", channels="1-10")
    assert s["excluded"]["3"].startswith("empty") and s["excluded"]["9"].startswith("dead")


def test_a_reading_with_a_bad_status_is_missing_not_sleep(ws):
    name = _dam(ws, "st.txt", 1440, 1, _ch1([]))
    lines = (ws / name).read_text().splitlines()
    for i in range(100, 120):                             # 20 bad-status rows
        cells = lines[i].split("\t")
        cells[3] = "0"
        cells[10:] = ["0"] * 32
        lines[i] = "\t".join(cells)
    (ws / name).write_text("\n".join(lines) + "\n")
    out = _call("sleep_summary", file_path=name, channels="1")
    assert out["per_channel"]["1"]["days"][0]["total_sleep_min"] == 0
    assert "20 reading(s) had a status other than 1" in out["status_note"]


def test_groups_give_means_over_their_channels(ws):
    out = _call("sleep_summary", file_path="bench_neuro_dead.txt", channels="1-8",
                groups="wt:1-4;mut:5-8")
    assert out["groups"]["wt"]["channels_used"] == [1, 2, 3, 4]
    assert out["groups"]["mut"]["excluded"] == [5]
    assert out["groups"]["wt"]["mean_per_channel_day"]["night_sleep_min"] == 30


def test_sleep_table_writes_the_rows_and_the_exclusions(ws):
    out = _call("sleep_table", file_path="bench_neuro_dead.txt", out_file="sleep.csv",
                channels="1-8")
    text = (ws / "sleep.csv").read_text()
    assert out["rows"] == 7 * 3 and "dead after" in text


# ── the periodogram ──────────────────────────────────────────────────────────────────────────


def _series(ws, name, values, bin_min=5):
    return _dam(ws, name, len(values), bin_min, lambda ch, i: values[i])


def test_the_chi_square_periodogram_finds_a_pure_24_h_sine(ws):
    t = np.arange(7 * 288) * 5 / 60
    _series(ws, "sine.txt", np.round(5 + 5 * np.sin(2 * np.pi * t / 24)))
    out = _call("periodogram", file_path="sine.txt", channel=1)
    assert abs(out["period_h"] - 24) <= 0.1 and out["rhythmic"]


def test_no_significant_peak_in_white_noise_in_95_of_100_runs():
    from packs.neuro.flysleep import chi_square

    periods = np.round(np.arange(18, 30.01, 0.1), 2)
    false = 0
    for seed in range(100):
        y = np.random.default_rng(seed).poisson(5, 2016).astype(float)
        r = chi_square(y, 5, periods, 0.01)
        false += bool(np.nanmax(r["power"] - r["threshold"]) > 0)
    assert false <= 5


def test_too_short_a_recording_is_refused(ws):
    _series(ws, "short.txt", [1] * 288)
    assert "two full cycles" in _refused("periodogram", file_path="short.txt", channel=1)


# ── tracking ─────────────────────────────────────────────────────────────────────────────────


def test_dlc_header_detection_and_an_unknown_bodypart_lists_the_real_ones(ws):
    said = _refused("tracking_summary", file_path="bench_neuro_dlc.csv", bodypart="tail",
                    fps=30, px_per_cm=10)
    assert "its bodyparts are nose" in said
    (ws / "plain.csv").write_text("frame,x,y\n0,1,2\n")
    assert "not a DeepLabCut CSV" in _refused("tracking_summary", file_path="plain.csv",
                                              bodypart="nose", fps=30, px_per_cm=10)


def test_a_gap_of_a_second_or_less_is_bridged_and_a_longer_one_is_not(ws):
    def dlc(name, bad):
        rows = ["scorer,s,s,s", "bodyparts,nose,nose,nose", "coords,x,y,likelihood"]
        rows += [f"{i},{10 * i},0,{0.1 if i in bad else 1}" for i in range(20)]
        (ws / name).write_text("\n".join(rows) + "\n")
        return name
    short = _call("tracking_summary", file_path=dlc("s.csv", {5, 6, 7, 8}), bodypart="nose",
                  fps=5, px_per_cm=10)                   # 4 → 9 is 1.0 s: bridged
    assert short["distance_cm"] == 19 and short["gaps_not_bridged"] == 0
    long = _call("tracking_summary", file_path=dlc("l.csv", {5, 6, 7, 8, 9}), bodypart="nose",
                 fps=5, px_per_cm=10)                    # 4 → 10 is 1.2 s: not bridged
    assert long["distance_cm"] == 13 and long["gaps_not_bridged"] == 1


def test_time_in_a_region_and_its_entries(ws):
    out = _call("tracking_summary", file_path="bench_neuro_dlc.csv", bodypart="nose", fps=10,
                px_per_cm=10, roi="rect:0,0,195,200")
    assert out["roi"]["time_s"] == 2.0 and out["roi"]["entries"] == 1   # x 0..190: 20 frames
    assert "roi must be" in _refused("tracking_summary", file_path="bench_neuro_dlc.csv",
                                     bodypart="nose", fps=10, px_per_cm=10, roi="square:1")
