"""
ROOM (Ido's GO of 1 Dec 2026, default off): ``SPECTRA_PLAN_ROOM=<signal>[:<T>[:<mix>]]`` draws the plan trainer's training
instances (catalog networks) in proportion to the learning signal they offer, as Prioritized Level Replay does (Jiang,
Grefenstette and Rocktaschel, ICML 2021): each instance once first, then rank-based priorities on a per-instance score
(``spread``: the mean positive advantage of the draw's K plans; ``rule``: the best plan's reward above the prior rule's,
paired on the same batches) mixed with a staleness term (``plan_trainer.RoomSampler``). With the flag unset the run is
the run without it. The sampler travels in ``trainer_state.pt`` under ``av2["room"]``, so a stop and a resume continue the
same draws.

CPU only, no datasets.  python -m pytest tests/test_plan_room.py -v
"""

import json
import os
import random
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.test_pruning import _init_static_conf  # noqa: E402

_init_static_conf()

from tests.test_plan_agent import V10_FLAGS, _instance  # noqa: E402
from src import fortify, plan_agent, plan_trainer  # noqa: E402
import src.run_recorder as recorder  # noqa: E402
import src.utils as utils  # noqa: E402

BASE = {"SPECTRA_PLAN_INSTANCES": "8", "SPECTRA_PLAN_K": "4", "SPECTRA_PLAN_BATCH": "2", "SPECTRA_PLAN_PROXY": "bn2",
        "SPECTRA_PLAN_REF_EVERY": "3", "SPECTRA_PLAN_SAVE_EVERY": "2", "SPECTRA_PLAN_SUMMARY_KAPPAS": "0.6",
        "SPECTRA_PLAN_NETS": "toy", "SPECTRA_PLAN_LR": "0.01"}
RULE = {"SPECTRA_PLAN_RESIDUAL": "sens", "SPECTRA_PLAN_RESIDUAL_ZMAX": "0.3", "SPECTRA_PLAN_MIN_WIDTH": "2"}
PER_JOB = ("SPECTRA_PLAN_STATE", "SPECTRA_PLAN_RESUME", "SPECTRA_PLAN_MAX_MINUTES", "SPECTRA_PLAN_INIT")
N_NETS = 3


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith(("SPECTRA_PLAN_", "SPECTRA_ALLOC_")):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(recorder, "record", lambda *a, **k: None)
    yield


@pytest.fixture
def v10_env(monkeypatch):
    for key, value in V10_FLAGS.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("SPECTRA_STATE_TOKENS", raising=False)


# ------------------------------------------------------------------ helpers


def _synthetic_reward(inst, scale=1.0):
    """A reward the K plans never tie on, that also draws from the three global RNGs (so a generator put back wrongly
    changes the result), and that spreads the plans ``scale`` times as far apart: the toy networks then differ in the
    learning signal they offer."""
    rows, widths0 = inst.pm.rows, inst.pm.widths0

    def reward(widths, proxy, batches):
        kept = sum((k + 1) * widths[row] / widths0[row] for k, row in enumerate(rows)) / len(rows)
        return scale * 10.0 * kept + float(torch.rand(())) + random.random() + float(np.random.rand())

    return reward


def _nets(n=N_NETS):
    """``{path: instance}``: ``n`` fresh toy networks, ``toy0.pt`` ..., each with its own synthetic reward."""
    by_path = {}
    for k in range(n):
        inst = _instance()
        inst.name = f"toy{k}.pt"
        inst.reward = _synthetic_reward(inst, 1.0 + k)
        by_path[inst.name] = inst
    return by_path


def _run(monkeypatch, folder, n=N_NETS, **knobs):
    """One trainer job on ``n`` toy networks under BASE plus ``knobs`` (the per-job flags unset unless given), writing to
    ``folder``: ``(lines, records)``. The global generators are seeded as a fresh job's are."""
    nets = _nets(n)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    monkeypatch.setattr(plan_agent.NetInstance, "from_env", classmethod(lambda cls, env, p, m, l, **kw: nets[p]))
    monkeypatch.setattr(plan_trainer, "out_dir", lambda: str(folder))
    for key in list(os.environ):  # review (2 Dec): every job is BASE plus its own knobs; nothing leaks from the last job
        if key.startswith(("SPECTRA_PLAN_", "SPECTRA_ALLOC_")) or key in PER_JOB:
            monkeypatch.delenv(key, raising=False)
    for key, value in {**BASE, **knobs}.items():
        monkeypatch.setenv(key, str(value))
    lines = []
    monkeypatch.setattr(utils, "print_flush", lambda s, *a, **k: lines.append(str(s)))
    plan_trainer.run(None, [(name, (None, None)) for name in nets])
    with open(folder / "plan_train.jsonl", encoding="utf-8") as fh:
        return lines, [json.loads(line) for line in fh]


def _steps(records):
    """The per-instance records without their wall-clock seconds."""
    return [{k: v for k, v in r.items() if k != "seconds"} for r in records if "it" in r]


def _weights(path):
    return plan_agent.read_blob(str(path))["state_dict"]


def _equal(a, b):
    if torch.is_tensor(a) or torch.is_tensor(b):
        return (torch.is_tensor(a) and torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape
                and torch.equal(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    return a == b


def _keep_states(monkeypatch):
    """Keep a copy of every trainer_state.pt as trainer_state_it<done>.pt (the trainer keeps only the newest)."""
    write = plan_trainer.write_state

    def keep(path, state):
        write(path, state)
        shutil.copyfile(path, os.path.join(os.path.dirname(path), f"trainer_state_it{state['done']:05d}.pt"))

    monkeypatch.setattr(plan_trainer, "write_state", keep)


def _sampler(scores, t=0.3, mix=0.0, signal="spread"):
    """A sampler whose instance i was drawn at iteration i with score ``scores[i]``."""
    sampler = plan_trainer.RoomSampler([f"n{i}" for i in range(len(scores))], signal, t, mix)
    for i, value in enumerate(scores):
        sampler.update(i, i, value)
    return sampler


# ------------------------------------------------------------------ 1. the parser


@pytest.mark.parametrize("raw, want", [
    ("spread", ("spread", 0.3, 0.3)), ("rule", ("rule", 0.3, 0.3)), ("rule:0.5", ("rule", 0.5, 0.3)),
    ("spread:1:0", ("spread", 1.0, 0.0)), ("rule:0.5:0.2", ("rule", 0.5, 0.2)), ("RULE:10:1", ("rule", 10.0, 1.0)),
    (" rule:0.3 ", ("rule", 0.3, 0.3)), ("off", None), ("", None)])
def test_plan_room_parses_the_documented_forms(monkeypatch, raw, want):
    monkeypatch.setenv("SPECTRA_PLAN_ROOM", raw)
    assert fortify.plan_room() == want


def test_plan_room_unset_is_off(monkeypatch):
    monkeypatch.delenv("SPECTRA_PLAN_ROOM", raising=False)
    assert fortify.plan_room() is None


@pytest.mark.parametrize("raw", ["room", "rule:0", "rule:11", "rule:0.3:1.5", "rule:a", "rule:0.3:0.3:1", "rule:-1",
                                 "rule:0.3:-0.1", "rule::0.2", "rule:nan", "rule:0.3:nan", "rule:inf", ":0.3", "1"])
def test_plan_room_refuses_what_is_not_the_form(monkeypatch, raw):
    monkeypatch.setenv("SPECTRA_PLAN_ROOM", raw)
    with pytest.raises(ValueError, match="SPECTRA_PLAN_ROOM") as err:
        fortify.plan_room()
    assert "expected spread or rule" in str(err.value)


# ------------------------------------------------------------------ 2. the settings, the line and the meta


def test_av2_settings_refuses_room_beside_the_family_sampler(monkeypatch):
    monkeypatch.setenv("SPECTRA_PLAN_ROOM", "rule")
    monkeypatch.setenv("SPECTRA_PLAN_SAMPLE", "family")
    with pytest.raises(ValueError, match="SPECTRA_PLAN_ROOM and SPECTRA_PLAN_SAMPLE=family are two instance samplers"):
        plan_trainer.av2_settings(plan_trainer.config())
    monkeypatch.delenv("SPECTRA_PLAN_ROOM")  # each alone is fine
    assert "room" not in plan_trainer.av2_settings(plan_trainer.config())
    monkeypatch.delenv("SPECTRA_PLAN_SAMPLE")
    monkeypatch.setenv("SPECTRA_PLAN_ROOM", "rule")
    assert "sample" not in plan_trainer.av2_settings(plan_trainer.config())


def test_av2_line_and_meta_show_the_room(monkeypatch):
    cfg = plan_trainer.config()
    assert plan_trainer.av2_settings(cfg) == {} and plan_trainer.av2_line({}) == ""  # unset: nothing
    monkeypatch.setenv("SPECTRA_PLAN_ROOM", "rule")
    av2 = plan_trainer.av2_settings(cfg)
    assert av2 == {"room": {"signal": "rule", "t": 0.3, "mix": 0.3}}
    assert plan_trainer.av2_line(av2) == " | av2: room=rule:0.3:0.3"
    assert plan_trainer.av2_meta(av2) == {"room": "rule:0.3:0.3"}
    assert plan_trainer.AV2_ORDER.index("room") == plan_trainer.AV2_ORDER.index("sample") + 1
    monkeypatch.setenv("SPECTRA_PLAN_ROOM", "spread:1:0")
    assert plan_trainer.av2_line(plan_trainer.av2_settings(cfg)) == " | av2: room=spread:1:0"


# ------------------------------------------------------------------ 3. the scores


def test_score_of_spread_and_rule():
    score_of = plan_trainer.RoomSampler.score_of
    assert score_of("spread", [1, 2, 3, 4]) == 0.5  # mean 2.5: (0.5 + 1.5) / 4
    assert score_of("spread", [2.0, 2.0, 2.0]) == 0.0
    assert score_of("rule", [1, 2, 3, 4], 3.5) == 0.5
    assert score_of("rule", [1, 2, 3, 4], 5) == 0.0
    assert score_of("rule", [1, 2, 3, 4], r_prior=4) == 0.0
    assert score_of("spread", [1.0, float("nan")]) == 0.0  # a non-finite score reads as 0
    with pytest.raises(ValueError, match="r_prior"):
        score_of("rule", [1, 2, 3])
    with pytest.raises(ValueError, match="unknown signal"):
        score_of("loss", [1, 2, 3])


def test_update_is_a_moving_average_that_the_first_draw_sets():
    sampler = plan_trainer.RoomSampler(["a", "b"], "spread", 0.3, 0.3)
    assert sampler.score == [None, None] and sampler.last == [-1, -1] and sampler.draws == [0, 0]
    sampler.update(0, 4, 2.0)
    assert sampler.score == [2.0, None] and sampler.last == [4, -1] and sampler.draws == [1, 0]
    sampler.update(0, 7, 1.0)
    assert sampler.score[0] == pytest.approx((1 - sampler.ALPHA) * 2.0 + sampler.ALPHA * 1.0)
    assert sampler.last[0] == 7 and sampler.draws[0] == 2 and sampler.ALPHA == 0.3


# ------------------------------------------------------------------ 4. the warm-up


def test_the_first_n_draws_visit_every_instance_once_and_priorities_wait_for_them():
    for seed in range(5):
        rng = random.Random(seed)
        sampler = plan_trainer.RoomSampler(list("abcde"), "spread", 0.3, 0.3)
        seen = []
        for it in range(5):
            assert sampler.probs(it) is None
            i = sampler.draw(rng, it)
            assert i not in seen
            seen.append(i)
            sampler.update(i, it, 1.0)
        assert sorted(seen) == list(range(5))
        probs = sampler.probs(5)
        assert probs is not None and len(probs) == 5 and sum(probs) == pytest.approx(1.0)


def test_the_warm_up_draws_uniformly_over_the_unvisited_by_the_callers_generator():
    sampler = plan_trainer.RoomSampler(list("abcd"), "spread", 0.3, 0.3)
    rng, twin = random.Random(3), random.Random(3)
    first = sampler.draw(rng, 0)
    assert first == twin.randrange(4)
    sampler.update(first, 0, 1.0)
    left = [i for i in range(4) if i != first]
    assert sampler.draw(rng, 1) == left[twin.randrange(3)]


# ------------------------------------------------------------------ 5. the priorities


def test_priorities_follow_the_rank_formula():
    sampler = _sampler([3.0, 2.0, 1.0], t=0.3, mix=0.0)
    raw = [(1.0 / rank) ** (1.0 / 0.3) for rank in (1, 2, 3)]
    want = [value / sum(raw) for value in raw]
    probs = sampler.probs(3)
    assert probs == pytest.approx(want) and sum(probs) == pytest.approx(1.0)
    assert probs[0] > probs[1] > probs[2] > 0
    # the rank, not the score's size, sets the priority: other scores in the same order give the same probabilities
    assert _sampler([30.0, 0.2, 0.1], t=0.3, mix=0.0).probs(3) == pytest.approx(want)
    # a tie goes to the lower index
    tied = _sampler([1.0, 1.0, 1.0], mix=0.0).probs(3)
    assert tied[0] > tied[1] > tied[2]
    # and the order follows the scores wherever they sit
    assert _sampler([1.0, 3.0, 2.0], mix=0.0).probs(3) == pytest.approx([want[2], want[0], want[1]])


def test_mix_one_is_the_normalised_staleness_and_mix_blends_the_two():
    stale = _sampler([3.0, 2.0, 1.0], mix=1.0).probs(3)  # last = 0, 1, 2 at it = 3: c = 3, 2, 1
    assert stale == pytest.approx([3 / 6, 2 / 6, 1 / 6])
    rank = _sampler([3.0, 2.0, 1.0], mix=0.0).probs(3)
    blend = _sampler([3.0, 2.0, 1.0], mix=0.3).probs(3)
    assert blend == pytest.approx([0.7 * a + 0.3 * b for a, b in zip(rank, stale)])
    # staleness grows with the wait: the instance drawn longest ago is the likeliest at mix 1 whatever its score
    sampler = _sampler([1.0, 2.0, 3.0], mix=1.0)
    sampler.update(2, 3, 3.0)
    assert sampler.probs(4) == pytest.approx([4 / 8, 3 / 8, 1 / 8])
    # all drawn at the very iteration asked about: the staleness is uniform
    fresh = plan_trainer.RoomSampler(list("ab"), "spread", 0.3, 1.0)
    fresh.update(0, 5, 1.0)
    fresh.update(1, 5, 2.0)
    assert fresh.probs(5) == pytest.approx([0.5, 0.5])


def test_a_smaller_temperature_puts_more_mass_on_rank_one():
    top = [_sampler([3.0, 2.0, 1.0], t=t, mix=0.0).probs(3)[0] for t in (10.0, 1.0, 0.3, 0.1)]
    assert top == sorted(top) and top[0] < top[1] < top[2] < top[3] and top[3] > 0.99
    assert _sampler([3.0, 2.0, 1.0], t=10.0, mix=0.0).probs(3)[0] < 0.4  # nearly uniform at T = 10


def test_draws_follow_the_probabilities():
    sampler = _sampler([3.0, 2.0, 1.0], t=0.5, mix=0.0)
    rng, counts = random.Random(0), [0, 0, 0]
    probs = sampler.probs(3)
    for _ in range(4000):
        counts[sampler.draw(rng, 3)] += 1
    assert [c / 4000 for c in counts] == pytest.approx(probs, abs=0.03)


# ------------------------------------------------------------------ 6. the state


def test_state_and_load_round_trip_the_same_next_draws():
    a = _sampler([3.0, 1.0, 2.0, 0.5])
    state = a.state()
    assert set(state) == {"names", "score", "last", "draws"} and state["names"] == ["n0", "n1", "n2", "n3"]
    b = plan_trainer.RoomSampler(["n0", "n1", "n2", "n3"], "spread", 0.3, 0.0)  # a's settings (the state holds none)
    b.load(state)
    ra, rb = random.Random(11), random.Random(11)
    seq_a, seq_b = [], []
    for it in range(4, 24):
        for sampler, rng, seq in ((a, ra, seq_a), (b, rb, seq_b)):
            i = sampler.draw(rng, it)
            sampler.update(i, it, ((i * 7 + it) % 5) * 0.1)
            seq.append(i)
    assert seq_a == seq_b and len(set(seq_a)) > 1
    assert a.state() == b.state()
    # a state saved mid-warm-up resumes the warm-up
    half = plan_trainer.RoomSampler(list("abc"), "spread", 0.3, 0.3)
    half.update(1, 0, 1.0)
    other = plan_trainer.RoomSampler(list("abc"), "spread", 0.3, 0.3)
    other.load(half.state())
    assert other.unvisited() == [0, 2] and other.probs(1) is None


def test_load_refuses_the_state_of_other_instances():
    sampler = _sampler([1.0, 2.0])
    for names in (["n0", "x"], ["n1", "n0"], ["n0"], ["n0", "n1", "n2"]):
        other = plan_trainer.RoomSampler(names, "spread", 0.3, 0.3)
        with pytest.raises(ValueError, match="SPECTRA_PLAN_ROOM: the state's instances"):
            other.load(sampler.state())


def test_av2_state_keeps_the_room_and_restore_refuses_a_state_without_it():
    sampler = _sampler([1.0, 2.0])
    assert plan_trainer.av2_state() is None
    kept = plan_trainer.av2_state(room=sampler)
    assert kept["room"] == sampler.state() and kept["ema"] is None and kept["adv_scale"] is None
    fresh = plan_trainer.RoomSampler(["n0", "n1"], "spread", 0.3, 0.3)
    plan_trainer.restore_av2({"av2": kept}, "state.pt", room=fresh)
    assert fresh.state() == sampler.state()
    with pytest.raises(ValueError, match="state.pt: the state carries no room"):
        plan_trainer.restore_av2({"av2": {"ema": None}}, "state.pt", room=fresh)
    with pytest.raises(ValueError, match="the state carries no room"):
        plan_trainer.restore_av2({}, "state.pt", room=fresh)


def test_the_log_line_names_the_warm_up_and_then_the_ends_of_the_ranking():
    sampler = plan_trainer.RoomSampler(list("abcde"), "rule", 0.3, 0.3)
    assert sampler.line(0) == "[plan] room rule at 0: warm-up, 5 of 5 instances unvisited"
    for i, value in enumerate([5.0, 4.0, 3.0, 2.0, 1.0]):
        sampler.update(i, i, value)
    assert sampler.line(5).startswith("[plan] room rule at 5: entropy ")
    line = sampler.line(5)
    top, bottom = re.search(r"top 3 (.*); bottom 3 (.*)$", line).groups()
    assert [part.split(" ")[0] for part in top.split(", ")] == ["a", "b", "c"]
    assert [part.split(" ")[0] for part in bottom.split(", ")] == ["e", "d", "c"]
    entropy = float(re.search(r"entropy (\d\.\d{3}) of the draw", line).group(1))
    assert 0.0 < entropy < 1.0
    assert _sampler([1.0]).line(1).split("entropy ")[1].startswith("1.000")  # one instance: nothing to choose


# ------------------------------------------------------------------ 7. the trainer, flag off


def test_flag_off_the_trainer_never_builds_the_sampler_and_the_run_is_unchanged(monkeypatch, tmp_path, v10_env):
    lines, records = _run(monkeypatch, tmp_path / "a")

    def built(*args, **kwargs):
        raise AssertionError("RoomSampler built with SPECTRA_PLAN_ROOM unset")

    with monkeypatch.context() as patched:
        patched.setattr(plan_trainer, "RoomSampler", built)
        again_lines, again_records = _run(monkeypatch, tmp_path / "b")
    assert not any("room" in r for r in records) and not any("room" in r for r in again_records)
    assert " room=" not in lines[0] and "| av2:" not in lines[0]
    assert not any(line.startswith("[plan] room ") for line in lines + again_lines)
    assert _steps(records) == _steps(again_records)
    assert _equal(_weights(tmp_path / "a" / "policy_latest.pt"), _weights(tmp_path / "b" / "policy_latest.pt"))
    assert "room" not in plan_agent.read_blob(str(tmp_path / "a" / "policy_latest.pt"))
    # the draws are the trainer's own: rng.choice over the instances, then the budget's kappa
    cfg, rng = plan_trainer.config(), random.Random(0)
    order = [f"toy{k}.pt" for k in range(N_NETS)]
    for r in _steps(records):
        assert r["net"] == rng.choice(order) and r["kappa"] == rng.uniform(cfg.kappa_lo, cfg.kappa_hi)


# ------------------------------------------------------------------ 8. the trainer, flag on


def _replay(records, signal, t=0.3, mix=0.3):
    """Rebuild the draws from the records alone: the sampler fed each record's score, the trainer's generator replayed
    (the instance, then the budget's kappa); every drawn index, kappa, probability and running score must agree."""
    cfg = plan_trainer.config()
    rng = random.Random(cfg.seed)
    sampler = plan_trainer.RoomSampler([f"toy{k}.pt" for k in range(N_NETS)], signal, t, mix)
    for r in records:
        it, room = r["it"], r["room"]
        idx = sampler.draw(rng, it)
        assert idx == room["i"] and r["net"] == f"toy{idx}.pt"
        assert r["kappa"] == rng.uniform(cfg.kappa_lo, cfg.kappa_hi)
        probs = sampler.probs(it)
        assert room["p"] == (None if probs is None else probs[idx])
        sampler.update(idx, it, room["s"])
        assert room["score"] == sampler.score[idx]


def test_spread_run_logs_the_room_and_draws_every_instance_first(monkeypatch, tmp_path, v10_env):
    lines, records = _run(monkeypatch, tmp_path, SPECTRA_PLAN_ROOM="spread", SPECTRA_PLAN_STATE="1")
    steps = _steps(records)
    assert len(steps) == 8 and all("room" in r for r in steps)
    first = [r["room"]["i"] for r in steps[:N_NETS]]
    assert sorted(first) == list(range(N_NETS))  # every instance in the first n draws, once each
    assert all(r["room"]["p"] is None for r in steps[:N_NETS])  # no priorities in the warm-up
    probs = [r["room"]["p"] for r in steps[N_NETS:]]
    assert all(p is not None and 0.0 < p < 1.0 for p in probs)
    assert all(set(r["room"]) == {"i", "s", "score", "p"} for r in steps)  # no r_prior under spread
    assert all(r["room"]["s"] >= 0.0 and r["room"]["score"] >= 0.0 for r in steps)
    for r in steps:  # the score is the mean positive advantage of the logged rewards
        assert r["room"]["s"] == pytest.approx(plan_trainer.RoomSampler.score_of("spread", r["rewards"]))
    _replay(steps, "spread")
    assert " | av2: room=spread:0.3:0.3" in lines[0]
    assert "[plan] room spread at 1: warm-up, 2 of 3 instances unvisited" in lines  # it == 0: the first line
    assert any(line.startswith("[plan] room spread at 3: entropy ") for line in lines)  # REF_EVERY 3: it = 3, 6
    assert any(line.startswith("[plan] room spread at 6: entropy ") for line in lines)
    assert plan_agent.read_blob(str(tmp_path / "policy_latest.pt"))["room"] == "spread:0.3:0.3"
    state = plan_agent.read_blob(str(tmp_path / "trainer_state.pt"))
    assert state["av2"]["room"]["names"] == ["toy0.pt", "toy1.pt", "toy2.pt"]
    assert sum(state["av2"]["room"]["draws"]) == 8 and state["done"] == 8


def test_rule_run_scores_the_room_above_the_prior_and_leaves_the_generators_as_without_it(monkeypatch, tmp_path,
                                                                                              v10_env):
    lines, records = _run(monkeypatch, tmp_path / "rule", SPECTRA_PLAN_ROOM="rule", **RULE)
    steps = _steps(records)
    assert len(steps) == 8 and all(set(r["room"]) == {"i", "s", "score", "p", "r_prior"} for r in steps)
    for r in steps:
        assert r["room"]["s"] == pytest.approx(max(0.0, max(r["rewards"]) - r["room"]["r_prior"]))
    _replay(steps, "rule")
    assert " | av2: room=rule:0.3:0.3" in lines[0]
    # the prior's extra reward draws from every global generator and puts them back: over the warm-up, whose draws do not
    # depend on the scores, the rewards, the records and the weights equal those of the spread run on the same net
    rule3, rule3_records = _run(monkeypatch, tmp_path / "rule3", SPECTRA_PLAN_ROOM="rule", SPECTRA_PLAN_INSTANCES="3",
                                **RULE)
    spread3, spread3_records = _run(monkeypatch, tmp_path / "spread3", SPECTRA_PLAN_ROOM="spread",
                                    SPECTRA_PLAN_INSTANCES="3", **RULE)
    a, b = _steps(rule3_records), _steps(spread3_records)
    assert [r["rewards"] for r in a] == [r["rewards"] for r in b] and [r["net"] for r in a] == [r["net"] for r in b]
    assert [r["loss"] for r in a] == [r["loss"] for r in b]
    assert _equal(_weights(tmp_path / "rule3" / "policy_latest.pt"), _weights(tmp_path / "spread3" / "policy_latest.pt"))
    assert all("r_prior" in r["room"] for r in a) and all("r_prior" not in r["room"] for r in b)


def test_rule_without_the_residual_refuses_at_the_first_draw(monkeypatch, tmp_path, v10_env):
    with pytest.raises(ValueError, match=re.escape("SPECTRA_PLAN_ROOM=rule needs the prior rule (prior_of returned None "
                                                   "for toy")):
        _run(monkeypatch, tmp_path, SPECTRA_PLAN_ROOM="rule")


def test_room_beside_the_family_sampler_is_refused_before_any_origin_is_read(monkeypatch, tmp_path, v10_env):
    with pytest.raises(ValueError, match="two instance samplers"):
        _run(monkeypatch, tmp_path, SPECTRA_PLAN_ROOM="spread", SPECTRA_PLAN_SAMPLE="family")
    assert not (tmp_path / "plan_train.jsonl").exists()


def test_room_beside_exit_is_refused_before_any_origin_is_read(monkeypatch, tmp_path, v10_env):
    with pytest.raises(ValueError, match="cannot be combined with SPECTRA_PLAN_ROOM"):
        _run(monkeypatch, tmp_path, SPECTRA_PLAN_ROOM="spread", SPECTRA_PLAN_K="4",
             SPECTRA_PLAN_EXIT="cem:2:2:0.6:8:1")
    assert not (tmp_path / "plan_train.jsonl").exists()


@pytest.mark.parametrize("signal, extra", [("spread", {}), ("rule", RULE)])
@pytest.mark.parametrize("stop", [2, 4])
def test_a_run_stopped_and_resumed_ends_where_the_uninterrupted_run_does(monkeypatch, tmp_path, v10_env, signal, extra,
                                                                           stop):
    knobs = {"SPECTRA_PLAN_ROOM": signal, "SPECTRA_PLAN_STATE": "1", **extra}
    _keep_states(monkeypatch)
    full_lines, full_records = _run(monkeypatch, tmp_path / "full", **knobs)
    state = tmp_path / "full" / f"trainer_state_it{stop:05d}.pt"
    kept = plan_agent.read_blob(str(state))
    assert kept["done"] == stop and kept["av2"]["room"]["names"] == ["toy0.pt", "toy1.pt", "toy2.pt"]
    # stop = 2 is inside the warm-up (two of three instances drawn), stop = 4 after it
    assert sum(1 for d in kept["av2"]["room"]["draws"] if d) == min(stop, N_NETS)
    b_lines, b_records = _run(monkeypatch, tmp_path / "b", SPECTRA_PLAN_RESUME=str(state), **knobs)
    assert f"[plan] resumed from {state} at {stop} instances" in b_lines
    assert _steps(b_records) == _steps(full_records)[stop:]
    draws_full = [r["room"]["i"] for r in _steps(full_records)]
    assert [r["room"]["i"] for r in _steps(b_records)] == draws_full[stop:]
    assert sorted(draws_full[:N_NETS]) == list(range(N_NETS)) and len(set(draws_full)) == N_NETS
    full = _weights(tmp_path / "full" / "policy_latest.pt")
    assert _equal(_weights(tmp_path / "b" / "policy_latest.pt"), full)
    assert any(float(v.abs().sum()) > 0 for v in full.values())
    sb = plan_agent.read_blob(str(tmp_path / "b" / "trainer_state.pt"))
    sf = plan_agent.read_blob(str(tmp_path / "full" / "trainer_state.pt"))
    assert sb["done"] == sf["done"] == 8 and _equal(sb["av2"]["room"], sf["av2"]["room"])
    assert _equal(sb["policy"], sf["policy"]) and _equal(sb["rng"], sf["rng"])


def test_resume_needs_the_same_room_and_the_same_instances(monkeypatch, tmp_path, v10_env):
    _run(monkeypatch, tmp_path / "a", SPECTRA_PLAN_ROOM="spread", SPECTRA_PLAN_STATE="1",
         SPECTRA_PLAN_MAX_MINUTES="1e-9")
    state = str(tmp_path / "a" / "trainer_state.pt")
    for knobs, want in (({}, "room='spread:0.3:0.3' (here None)"),
                        ({"SPECTRA_PLAN_ROOM": "spread:0.5"}, "room='spread:0.3:0.3' (here 'spread:0.5:0.3')"),
                        ({"SPECTRA_PLAN_ROOM": "rule", **RULE}, "room='spread:0.3:0.3' (here 'rule:0.3:0.3')")):
        with pytest.raises(ValueError, match=re.escape(want)):
            _run(monkeypatch, tmp_path / "b", SPECTRA_PLAN_RESUME=state, **knobs)
    # a state written without the flag does not resume under it
    _run(monkeypatch, tmp_path / "c", SPECTRA_PLAN_STATE="1", SPECTRA_PLAN_MAX_MINUTES="1e-9")
    with pytest.raises(ValueError, match=re.escape("room=None (here 'spread:0.3:0.3')")):
        _run(monkeypatch, tmp_path / "d", SPECTRA_PLAN_ROOM="spread",
             SPECTRA_PLAN_RESUME=str(tmp_path / "c" / "trainer_state.pt"))
    # other networks under the same flag are refused too (the meta's net list differs; the sampler's own names check
    # is covered above)
    other = "nets=['toy0.pt', 'toy1.pt', 'toy2.pt'] (here ['toy0.pt', 'toy1.pt'])"
    with pytest.raises(ValueError, match=re.escape(other)):
        _run(monkeypatch, tmp_path / "e", n=2, SPECTRA_PLAN_ROOM="spread", SPECTRA_PLAN_RESUME=state)
