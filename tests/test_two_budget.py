"""
Two budgets at once (``SPECTRA_ALLOC_BUDGET=both``, ``src/two_budget.py``; phase A, 1 Dec 2026; default off):

* the flags and the size point ``both:F,P`` (``fortify.eval_size_points`` / ``size_point_label`` / ``size_point_reached``);
* the two-knob landing ``two_budget.land_both`` on plans written by hand (a hit, θ = 0 as it is, P below and above what
  the tilt reaches, a band the plans step over);
* the tilt's direction against the brief's r_g (the half cut's params share over its FLOPs share);
* flag off: every kind's plan, lines, records and one walk are those of an untouched tree
  (TWO_BUDGET_BASELINE_TREE, default /home/paretsky/scratch_audit/tree_v43; skipped without one);
* on real checkpoints (TWO_BUDGET_ZOO, default /home/paretsky/spectra_pretrained_networks; skipped without them):
  ``sens_cost`` and ``sens_thresh`` land the plan the walk aims at within the band under F and under P, for a P below and a
  P above what the rule keeps alone (where whole widths step over the band, a grid step or two lands it:
  ``_Site.polish``); θ = 0 is the rule's own plan; the INFEASIBLE path in both directions; ``uniform`` is never tilted;
* the walk (a ``NetworkEnv`` that really cuts) ends at the first network at or below both targets, within 0.01 of each;
  an INFEASIBLE plan walks to its own params with no stall fallback; a saved plan replayed as ``widths`` lands on the
  same network bit for bit;
* the frozen plan agent (plain, residual and menu) under the same caps.

CPU only, tiny random calibration batches.  OMP_NUM_THREADS=4 python -m pytest -q tests/test_two_budget.py
On the BGU login node a python process is ended after about six minutes, and the whole file takes longer: run it in
several processes there (a few node ids each), with TWO_BUDGET_CACHE=<dir> so that the rules' own plans on the real
checkpoints (probes and a landing each) are measured once and read back by the later processes.
"""

import copy
import inspect
import json
import math
import os
import pickle
import random
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.test_pruning import _init_static_conf  # noqa: E402

_init_static_conf()

from NetworkFeatureExtraction.src.ModelWithRows import ModelWithRows  # noqa: E402
from src import alloc_walk, fortify, plan_agent, state_dump, two_budget  # noqa: E402
import src.channel_groups as channel_groups  # noqa: E402
import src.group_sensitivity as group_sensitivity  # noqa: E402
import src.run_recorder as recorder  # noqa: E402
import src.utils as utils  # noqa: E402
import a2c_agent_reinforce_runner as runner  # noqa: E402
from src.NetworkEnv import NetworkEnv, EVAL_TEST  # noqa: E402
from spectra_models_instantiation import thin_res_net  # noqa: E402
from tests.test_plan_agent import V10_FLAGS, _loader, _randomize_norms, toy_state  # noqa: E402
from tests.test_plan_menu import MENU_FLAG, MENU_META, RESIDUAL_META, _hot_policy, _save  # noqa: E402
from tests.test_v10_fixed_target import _target_env  # noqa: E402
from tests.test_v25_plan_resume import _equal  # noqa: E402

SHAPE = (3, 32, 32)
RATES = {0: 1.0, 1: 0.9, 2: 0.8, 3: 0.7, 4: 0.6}
ZOO_DIR = os.environ.get("TWO_BUDGET_ZOO", "/home/paretsky/spectra_pretrained_networks")
BASELINE = os.environ.get("TWO_BUDGET_BASELINE_TREE", "/home/paretsky/scratch_audit/tree_v43")
CACHE_DIR = os.environ.get("TWO_BUDGET_CACHE", "")  # optional: the rules' own plans kept on disk between processes
CKPT = {"r20w8": ("resnet20", "thin_res_net.py", "resnet20-width8_cifar100_thin-res-net_60.09_0.072_10.72.pt"),
        "mb075": ("mobilenet_v2x075", "mobilenetv2_chenyaofo.py", "mobilenet-v2x0.75_cifar100_chenyaofo_73.61_1.48_118.86.pt"),
        "v16": ("vgg16_bn", "vgg_chenyaofo.py", "vgg16_bn_cifar100_chenyaofo_74_15.3_627.54.pt")}
FLAG_PREFIXES = ("SPECTRA_ALLOC_", "SPECTRA_PLAN_", "SPECTRA_FIXED_TARGET", "SPECTRA_EVAL_", "SPECTRA_MIN_WIDTH",
                 "SPECTRA_GROUP_ONCE", "SPECTRA_STEM_ROWS", "SPECTRA_WIDTH_LADDER", "SPECTRA_ACTION_", "SPECTRA_PROTECT_STREAMS",
                 "SPECTRA_FORTIFY", "SPECTRA_SENS_", "SPECTRA_CUT_RANK")
# the registered eval line's walk (T1's): a FLOPs target, group-once, the walk's width floor, the grid rounding
CELL = {"SPECTRA_FIXED_TARGET": "1", "SPECTRA_FIXED_TARGET_METRIC": "flop", "SPECTRA_GROUP_ONCE_PER_PASS": "1",
        "SPECTRA_ALLOC_GRID_ROUND": "1", "SPECTRA_PLAN_MIN_WIDTH": "walk", "SPECTRA_EVAL_POLICY": "alloc"}
TOL = 0.01  # the band under each target, and the realizable-arm rule
_MODELS, _KEPT = {}, {}
_REAL_PROBE = group_sensitivity.group_sensitivity
_REAL_PLAN = alloc_walk.plan_targets


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith(FLAG_PREFIXES):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(recorder, "record", lambda *a, **k: None)
    yield


# ------------------------------------------------------------------ helpers


def _one(point, kind_name):
    """The single-budget cell's flags: the FLOPs budget and its size point."""
    return {"SPECTRA_ALLOC_KIND": kind_name, "SPECTRA_ALLOC_BUDGET": "flops", "SPECTRA_EVAL_SIZE_POINTS": f"flop:{point:g}"}


def _two(point, params, kind_name):
    """The two-budget cell's flags: ``both``, P, and the size point that names the pair."""
    return {"SPECTRA_ALLOC_KIND": kind_name, "SPECTRA_ALLOC_BUDGET": "both", "SPECTRA_ALLOC_PARAMS_TARGET": f"{params:.6f}",
            "SPECTRA_EVAL_SIZE_POINTS": f"both:{point:g},{params:.6f}"}


def _model(net):
    """A real checkpoint of ``CKPT`` (the test is skipped without it), or ``rnd<width>``, a thin ResNet-20 at random
    init with randomized norms; built once."""
    if net not in _MODELS:
        if net.startswith("rnd"):
            torch.manual_seed(0)
            model = thin_res_net.resnet20(num_classes=100, large_input=False, width=int(net[3:])).eval()
            _randomize_norms(model)
        else:
            arch, script, name = CKPT[net]
            path = os.path.join(ZOO_DIR, name)
            if not os.path.exists(path):
                pytest.skip(f"{path} is not here (set TWO_BUDGET_ZOO)")
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(utils, "print_flush", lambda *a, **k: None)
                model = utils.load_model_from_script(arch, "cifar-100", str(ROOT / "spectra_models_instantiation" / script),
                                                     path, {}, 100, SHAPE).eval()
        _MODELS[net] = model
    return _MODELS[net]


def _seed_all(seed):
    """Every global generator at one state, as a fresh job starts: the states a plan leaves are then comparable
    between calls and between processes."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _batches(n=2, batch=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(batch, *SHAPE, generator=g), torch.randint(0, 100, (batch,), generator=g)) for _ in range(n)]


def _plan(model):
    return group_sensitivity.group_plan(ModelWithRows(model))


def _sizes(model, widths):
    """``(params, FLOPs)`` a plan keeps of ``model``'s, by a real one-shot cut made here."""
    plan = _plan(model)
    origin = {row: int(group.width) for group, row in plan}
    table = {row: int(widths.get(row, origin[row])) for row in origin}
    cut = alloc_walk.cut_to(model, plan, plan_agent.rates_of(table, origin), SHAPE)
    return (utils.calc_num_parameters(cut) / float(utils.calc_num_parameters(model)),
            utils.calc_flops(cut, SHAPE) / float(utils.calc_flops(model, SHAPE)))


def _rule_plan(net, kind_name, point):
    """A rule's own single-budget plan on ``net`` at the FLOPs point, as ``_state`` asks ``plan_targets`` for it (the
    undershoot, the walk's width floor), measured once per network and keep on tiny random batches."""
    point = round(float(point), 6)                              # the stub hands back target + 0.02
    model = _model(net)

    def probe(m, plan, batches, shape, keep=group_sensitivity.SENS_KEEP, costs=None):
        sens, base, raw = _probes(net, keep)
        if costs is not None:
            costs.update(raw)
        return dict(sens), base

    def measure():
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(group_sensitivity, "group_sensitivity", probe)
            mp.setattr(utils, "print_flush", lambda *a, **k: None)
            return _REAL_PLAN(model, _batches(), SHAPE, kind_name, point - 0.02, 0.5, 0.1, budget="flops", min_width=2)

    widths, info = _kept(net, f"plan_{net}_{kind_name}_{point:g}", measure)
    return dict(widths), copy.deepcopy(info)


def _kept(net, name, compute):
    """``compute()`` once per ``name``: in this process and, for a real checkpoint under TWO_BUDGET_CACHE, on disk, so
    that the processes a chunked run is cut into share what is measured once."""
    if name not in _KEPT:
        path = os.path.join(CACHE_DIR, name + ".pkl") if CACHE_DIR and net in CKPT else ""
        if path and os.path.exists(path):
            with open(path, "rb") as fh:
                _KEPT[name] = pickle.load(fh)
        else:
            _KEPT[name] = compute()
            if path:
                os.makedirs(CACHE_DIR, exist_ok=True)
                with open(path + ".tmp", "wb") as fh:
                    pickle.dump(_KEPT[name], fh)
                os.replace(path + ".tmp", path)
    return _KEPT[name]


def _probes(net, keep):
    """``(loss rises, base loss, costs)`` of every group of ``net`` cut alone to ``keep``: the rules' measurement
    (``group_sensitivity.group_sensitivity`` with its costs) on the tiny random batches, once per network and keep."""
    model = _model(net)

    def measure():
        raw = {}
        sens, base = _REAL_PROBE(model, _plan(model), _batches(), SHAPE, keep=keep, costs=raw)
        return sens, base, raw

    return _kept(net, f"probe_{net}_{float(keep):g}", measure)


def _stub_plans(mp, net):
    """``_state`` plans its rule from ``_rule_plan`` (the rule's real plan, measured once) and reads no loader; a
    ``widths`` table is still read by the real ``plan_targets``."""
    def stub(model, batches, input_shape, kind_name, target, a=0.5, keep_floor=0.1, iters=16, tol=0.003, budget="params",
             min_width=1, tilt_hold=None):
        if kind_name == "widths":
            return _REAL_PLAN(model, batches, input_shape, kind_name, target, a, keep_floor, iters, tol, budget, min_width)
        assert (a, keep_floor, budget, min_width) == (0.5, 0.1, "flops", 2)
        return _rule_plan(net, kind_name, target + 0.02)

    mp.setattr(alloc_walk, "plan_targets", stub)
    mp.setattr(group_sensitivity, "calibration_batches", lambda loader, n, device: _batches())


def _flags(mp, flags):
    for key in list(os.environ):
        if key.startswith(FLAG_PREFIXES):
            mp.delenv(key, raising=False)
    for key, value in {**CELL, **flags}.items():
        mp.setenv(key, str(value))


def _plan_only(net, flags, point, stub=True, env=None):
    """``alloc_walk._state`` under the cell's flags plus ``flags`` on a copy of ``net``: the plan and its grid rounding
    as the walk's first decision makes them, without the walk."""
    with pytest.MonkeyPatch.context() as mp:
        _flags(mp, flags)
        lines, records = [], []
        mp.setattr(utils, "print_flush", lambda s, *a, **k: lines.append(str(s)))
        mp.setattr(recorder, "record", lambda event, **k: records.append((event, k)))
        if stub:
            _stub_plans(mp, net)
        if env is None:
            env = types.SimpleNamespace(selected_net_path=f"/zoo/{net}.pt", current_model=copy.deepcopy(_model(net)),
                                        target_keep=point, train_loader=None, _input_shape=lambda: SHAPE,
                                        conf=types.SimpleNamespace(device="cpu", compression_rates_dict=RATES, passes=6))
        _seed_all(0)
        entry = alloc_walk._state(env)
        return types.SimpleNamespace(entry=entry, lines=lines, records=records, env=env, rng=alloc_walk.rng_snapshot())


def _alone(net, kind_name, point):
    """The single-budget cell's plan on ``net`` (``_plan_only`` under ``flops``) with what the plan the walk aims at
    keeps for real, once per (network, kind, point)."""
    def measure():
        _rule_plan(net, kind_name, point)                       # measured before, never inside _state: its cuts draw
        one = _plan_only(net, _one(point, kind_name), point)
        params, flops = _sizes(_model(net), one.entry["widths"])
        return {"entry": one.entry, "lines": one.lines, "records": one.records, "rng": one.rng, "params": params,
                "flops": flops}

    return types.SimpleNamespace(**copy.deepcopy(_kept(net, f"alone_{net}_{kind_name}_{point:g}", measure)))


def _walk(net, flags, point, seed=1, limit=600):
    """The cell's walk on a copy of ``net`` under ``flags``: ``alloc_walk.action`` on a ``NetworkEnv`` that really cuts
    (recovery skipped, val scripted, the env's own group-once lock, landing and end), with the runner's trajectory
    points, kept candidates, size-point selection and, under two budgets, its landing line."""
    with pytest.MonkeyPatch.context() as mp:
        _flags(mp, flags)
        lines, records = [], []
        mp.setattr(utils, "print_flush", lambda s, *a, **k: lines.append(str(s)))
        mp.setattr(recorder, "record", lambda event, **k: records.append((event, k)))
        _stub_plans(mp, net)
        _seed_all(seed)
        origin = _model(net)
        model = copy.deepcopy(origin)
        env, _seen = _target_env(model, target=point, accs=[0.9] * (limit + 10), passes=6)
        del env._register_group_lock
        env.conf.compression_rates_dict = RATES
        env.conf.seed = seed
        env.original_flops = utils.calc_flops(model, SHAPE)
        env.data_dict = {env.selected_net_path: (copy.deepcopy(origin), None)}
        size_points = fortify.eval_size_points()
        points, candidates = [runner._traj_capture(env, -1, 1.0, 0.5, 0.6)], {}
        done, steps = False, 0
        while not done and steps < limit:
            legal = env.legal_action_mask(device="cpu")
            pick = int(alloc_walk.action(env, legal, RATES, "cpu").item())
            assert bool(legal[pick])
            _, _, done = env.step(RATES[pick])
            if RATES[pick] < 1.0:
                points.append(runner._traj_capture(env, steps, RATES[pick], 0.5, 0.6))
                runner._keep_final_ft_candidates(env, points[-1], candidates, size_points, 10.0)
            steps += 1
        sized = fortify.select_size_points(points, size_points)
        landed = two_budget.landing(env, env.selected_net_path, points) if fortify.alloc_both() else None
        entry = env._alloc_walk[env.selected_net_path]
        return types.SimpleNamespace(env=env, lines=lines, records=records, done=done, steps=steps, points=points,
                                     candidates=candidates, sized=sized, landed=landed, entry=entry,
                                     param=float(env.param_ratio()), flop=float(env.flops_ratio()),
                                     digest=alloc_walk.state_digest(env.current_model))


def _both_line(lines):
    """The plan's one ``[alloc] both:`` line (``two_budget.finish``), not the walk's landing line."""
    found = [line for line in lines if line.startswith("[alloc] both:") and " landed at step " not in line
             and " did not land" not in line]
    assert len(found) == 1, found
    return found[0]


def _scored_policy(seed):
    """A policy without a menu, far from its zero init: a random score head."""
    policy = plan_agent.PlanPolicy(63)
    with torch.no_grad():
        policy.head.weight.normal_(std=0.5, generator=torch.Generator().manual_seed(seed))
    return policy


# ------------------------------------------------------------------ the flags and the size point


def test_flags_default_off_and_the_budget_reads_both_as_flops(monkeypatch):
    assert not fortify.alloc_both() and not two_budget.active() and alloc_walk._two_budget() is None
    assert alloc_walk.budget() == "params" and alloc_walk.BUDGETS == ("params", "flops")
    monkeypatch.setenv("SPECTRA_ALLOC_BUDGET", " Both ")
    assert fortify.alloc_both() and two_budget.active() and alloc_walk._two_budget() is two_budget
    assert alloc_walk.budget() == "flops"                       # every FLOPs path runs as under flops
    monkeypatch.setenv("SPECTRA_ALLOC_BUDGET", "flops")
    assert not fortify.alloc_both() and alloc_walk.budget() == "flops"
    monkeypatch.setenv("SPECTRA_ALLOC_BUDGET", "neither")
    with pytest.raises(ValueError, match="expected one of"):
        alloc_walk.budget()
    # knob 1's bisection is plan_targets' own
    defaults = inspect.signature(alloc_walk.plan_targets).parameters
    assert (two_budget.LAND_ITERS, two_budget.LAND_TOL) == (defaults["iters"].default, defaults["tol"].default)
    assert two_budget.BAND == alloc_walk.GRID_BAND == 0.01 and two_budget.LANDED_TOL == 0.01


def test_params_target_comes_from_the_flag_or_the_size_point_and_they_must_agree(monkeypatch):
    with pytest.raises(ValueError, match="needs SPECTRA_ALLOC_PARAMS_TARGET"):
        two_budget.params_target()
    monkeypatch.setenv("SPECTRA_EVAL_SIZE_POINTS", "both:0.2,0.15")
    assert two_budget.params_target() == 0.15                   # the size point alone names it
    monkeypatch.setenv("SPECTRA_ALLOC_PARAMS_TARGET", "0.15")
    assert two_budget.params_target() == 0.15
    monkeypatch.setenv("SPECTRA_ALLOC_PARAMS_TARGET", "0.16")
    with pytest.raises(ValueError, match="name two params targets"):
        two_budget.params_target()
    monkeypatch.delenv("SPECTRA_EVAL_SIZE_POINTS")
    assert two_budget.params_target() == 0.16
    for raw in ("0", "1", "1.5", "-0.2", "x"):
        monkeypatch.setenv("SPECTRA_ALLOC_PARAMS_TARGET", raw)
        with pytest.raises(ValueError, match=r"a fraction in \(0, 1\)"):
            two_budget.params_target()


def test_the_both_size_point_parses_labels_and_leaves_the_other_kinds_alone(monkeypatch):
    for raw, want in (("flop:0.45,0.2", (("flop", 0.45), ("flop", 0.2))), ("param:0.6", (("param", 0.6),)),
                      ("FLOPS:0.2", (("flop", 0.2),)), ("", ()), ("width:0.5", ()), ("flop:x,0.3", (("flop", 0.3),))):
        monkeypatch.setenv("SPECTRA_EVAL_SIZE_POINTS", raw)
        assert fortify.eval_size_points() == want               # as before
    assert fortify.size_point_label("flop", 0.2) == "size_flop0.20" and fortify.size_point_label("param", 0.471) == "size_param0.47"
    monkeypatch.setenv("SPECTRA_EVAL_SIZE_POINTS", " Both:0.2, 0.15 ")
    assert fortify.eval_size_points() == (("both", (0.2, 0.15)),)
    assert fortify.size_point_label("both", (0.2, 0.15)) == "size_both0.20_0.15"
    assert fortify.size_point_text("both", (0.2, 0.15)) == "both:0.2,0.15" and fortify.size_point_text("flop", 0.45) == "flop:0.45"
    assert fortify.both_targets("size_both0.20_0.15") == {"flop_target": 0.2, "param_target": 0.15}
    assert fortify.both_targets("size_both0.20_0.15+scratch") == {"flop_target": 0.2, "param_target": 0.15}
    assert fortify.both_targets("size_flop0.20") == {} and fortify.both_targets("val_best") == {}
    for raw in ("both:0.2", "both:0.2,0.15,0.1", "both:0.2,x", "both:0,0.15", "both:0.2,1"):
        monkeypatch.setenv("SPECTRA_EVAL_SIZE_POINTS", raw)
        with pytest.raises(ValueError, match="SPECTRA_EVAL_SIZE_POINTS"):
            fortify.eval_size_points()                          # a malformed pair is refused, never ignored
    monkeypatch.setenv("SPECTRA_EVAL_SIZE_POINTS", "flop:0.2")
    assert fortify.both_targets("size_flop0.20") == {}


def test_a_both_point_is_reached_on_the_walks_measure_and_the_other_kinds_as_before():
    points = [{"step": -1, "param": 1.0, "flop": 1.0, "both": 1.3}, {"step": 0, "param": 0.5, "flop": 0.19, "both": 0.6},
              {"step": 1, "param": 0.16, "flop": 0.18, "both": 0.2 + 5e-13}, {"step": 2, "param": 0.1, "flop": 0.1, "both": 0.13},
              {"step": 3, "param": 0.1, "flop": 0.1}]
    target = (0.2, 0.15)
    assert [fortify.size_point_reached(p, "both", target) for p in points] == [False, False, True, True, False]
    assert [fortify.size_point_reached(p, "flop", 0.19) for p in points] == [False, True, True, True, True]
    assert [fortify.size_point_reached(p, "param", 0.16) for p in points] == [False, False, True, True, True]
    sized = fortify.select_size_points(points, (("both", target), ("flop", 0.19), ("param", 0.05)))
    assert sized == {"size_both0.20_0.15": points[2], "size_flop0.19": points[1], "size_param0.05": None}


# ------------------------------------------------------------------ the two-knob landing on plans written by hand


def test_tilted_and_shifted_are_the_same_tilt_and_theta_zero_returns_the_weights():
    w, d = {1: 0.5, 2: 2.0, 3: 1.0}, {1: 1.0, 2: -0.5, 3: 0.0}
    assert two_budget.tilted(w, d, 0.0) == w and two_budget.tilted(w, d, 0.0) is not w
    out = two_budget.tilted(w, d, 0.4)
    assert out == pytest.approx({1: 0.5 * math.exp(0.4), 2: 2.0 * math.exp(-0.2), 3: 1.0})
    z = {row: math.log(v) for row, v in w.items()}
    assert two_budget.shifted(z, d, 0.0) == z
    assert {row: math.exp(v) for row, v in two_budget.shifted(z, d, 0.4).items()} == pytest.approx(out)   # odds, tilted
    huge = two_budget.tilted({1: 1.0}, {1: 10.0}, 100.0)
    assert huge[1] == math.exp(alloc_walk.TILT_Z_CLIP)          # clipped before exp, as SAMENET's tilt
    costs = {1: (10.0, 100.0), 2: (30.0, 100.0), 3: (0.0, 5.0)}
    r = two_budget.ratios(costs)
    assert r[1] == pytest.approx((10 / 40) / (100 / 200)) and r[2] == pytest.approx((30 / 40) / (100 / 200)) and r[3] == 1.0


def _toy(params_at, calls=None):
    """A plan family for ``land_both``: one weight whose tilt is exp(θ), so ``land`` hands back θ itself."""
    def land(weights):
        theta = math.log(weights[0])
        if calls is not None:
            calls.append(round(theta, 9))
        return theta

    return {0: 1.0}, {0: 1.0}, land, params_at


def test_land_both_takes_zero_as_it_is_and_finds_theta_on_either_side():
    smooth = lambda theta: 0.30 - 0.2 * math.tanh(theta)                      # falls with θ, as kept params do
    calls = []
    theta, landing, report = two_budget.land_both(*_toy(smooth, calls), 0.295, 0.305)
    assert (theta, landing, report["hit"], report["why"]) == (0.0, 0.0, True, None) and calls == [0.0]   # no search
    for lo, hi in ((0.20, 0.21), (0.39, 0.40), (0.105, 0.115), (0.48, 0.49)):
        theta, landing, report = two_budget.land_both(*_toy(smooth), lo, hi)
        assert report["hit"] and lo <= smooth(theta) <= hi and landing == pytest.approx(theta)
        assert (theta > 0) == (hi < 0.30) and report["monotone"] and report["params"] == pytest.approx(smooth(theta))
        assert abs(theta) <= two_budget.SCAN[-1] and 0.0 in report["tried"]
    memo = {}
    first = two_budget.land_both(*_toy(smooth), 0.20, 0.21, memo=memo)
    calls = []
    again = two_budget.land_both(*_toy(smooth, calls), 0.20, 0.21, memo=memo)
    assert again[0] == first[0] and calls == []                               # the memo keeps the landings


def test_land_both_reports_a_target_out_of_reach_in_both_directions_and_a_band_stepped_over():
    smooth = lambda theta: 0.30 - 0.2 * math.tanh(theta)                      # reaches (0.1, 0.5)
    theta, _landing, report = two_budget.land_both(*_toy(smooth), 0.04, 0.05)
    assert not report["hit"] and report["why"] == "low" and theta == two_budget.SCAN[-1]      # the closest: the far end
    assert report["params"] == pytest.approx(smooth(theta)) and report["params"] > 0.05
    theta, _landing, report = two_budget.land_both(*_toy(smooth), 0.60, 0.61)
    assert not report["hit"] and report["why"] == "high" and theta == -two_budget.SCAN[-1]
    stepped = lambda theta: 0.30 if theta < 0.3 else 0.20                     # whole widths: nothing between
    theta, _landing, report = two_budget.land_both(*_toy(stepped), 0.24, 0.25)
    assert not report["hit"] and report["why"] == "step" and stepped(theta) in (0.30, 0.20)
    assert abs(report["params"] - 0.245) == pytest.approx(0.045) or abs(report["params"] - 0.245) == pytest.approx(0.055)
    bumpy = lambda theta: 0.30 - 0.2 * math.tanh(theta) + (0.004 if 0.1 < theta < 0.2 else 0.0)   # not monotone
    theta, _landing, report = two_budget.land_both(*_toy(bumpy), 0.20, 0.21)
    assert report["hit"] and 0.20 <= bumpy(theta) <= 0.21                     # the scan does not need monotone plans


def test_band_sits_under_the_target_on_the_grid_and_under_the_undershoot_without_it():
    assert two_budget.band(0.15, 0.20, 0.18, True) == pytest.approx((0.14, 0.15))
    assert two_budget.band(0.15, 0.20, 0.18, False) == pytest.approx((0.125, 0.135))
    assert two_budget.band(0.15, 0.20, 0.20, False) == pytest.approx((0.145, 0.155))
    assert two_budget._inside(0.14, 0.14, 0.15) and two_budget._inside(0.15, 0.14, 0.15)
    assert not two_budget._inside(0.1399, 0.14, 0.15) and two_budget._miss(0.16, 0.14, 0.15) == pytest.approx(0.01)
    assert two_budget._miss(0.145, 0.14, 0.15) == 0.0


def test_the_direction_is_minus_log_r_of_the_half_cut_costs():
    model = _model("rnd8")
    plan = _plan(model)
    rows = [row for _g, row in plan]
    fm = plan_agent.FlopModel(model, plan, SHAPE)
    raw = {}
    group_sensitivity.group_sensitivity(model, plan, _batches(1, 4), SHAPE, costs=raw)     # the rules' own measurement
    r, d = two_budget.ratios(raw), two_budget.direction(fm, fm.pm, rows)
    offsets = [math.log(r[row]) + d[row] for row in rows]
    assert max(offsets) - min(offsets) < 1e-9                   # d_g = -log r_g up to one constant
    assert max(d.values()) - min(d.values()) > 1.0              # three stages: the ratio spans more than e
    skipped = two_budget.direction(fm, fm.pm, rows, skip={rows[0]})
    assert skipped[rows[0]] == 0.0
    # the weights' spread a tilt adds buys knob 1 the halvings it costs
    w = {row: 1.0 + 0.1 * k for k, row in enumerate(rows)}
    assert two_budget._iters(w, w) == two_budget.LAND_ITERS
    tilted = two_budget.tilted(w, d, 2.0)
    extra = two_budget._iters(tilted, w) - two_budget.LAND_ITERS
    assert extra == math.ceil(two_budget._spread(tilted) - two_budget._spread(w)) > 0


def test_polish_steps_a_plan_into_the_params_band_on_the_grid_and_keeps_the_flops(monkeypatch):
    for key, value in CELL.items():
        monkeypatch.setenv(key, value)
    model = _model("rnd8")
    env = types.SimpleNamespace(conf=types.SimpleNamespace(device="cpu", compression_rates_dict=RATES, passes=6),
                                _input_shape=lambda: SHAPE)
    site = two_budget._Site(env, model, 0.45)
    rows = site.rows
    priority = {row: 1.0 + 0.01 * k for k, row in enumerate(rows)}
    aimed = site.aimed({row: max(2, int(round(0.62 * site.origin[row]))) for row in rows}, priority, "sens")
    flops, params = site.fm.kept(aimed), site.pm.kept(aimed)
    assert 0.44 - 1e-9 <= flops <= 0.45 + 1e-9 and all(aimed[row] in site.grids[row] for row in rows)
    assert site.polish(aimed, priority, params - 0.002, params + 0.002) == (aimed, 0)       # inside: nothing moves
    assert site.polish(aimed, None, params + 0.01, params + 0.02) == (aimed, 0)             # no order: nothing moves
    for lo, hi in ((params + 0.004, params + 0.014), (params - 0.014, params - 0.004)):
        stepped, moves = site.polish(aimed, priority, lo, hi)
        changed = [row for row in rows if stepped[row] != aimed[row]]
        assert 1 <= len(changed) <= moves <= 2 * two_budget.POLISH_ROUNDS
        assert lo - 1e-9 <= site.pm.kept(stepped) <= hi + 1e-9                  # landed, on the cost models
        assert 0.44 - 1e-9 <= site.fm.kept(stepped) <= 0.45 + 1e-9              # and the FLOPs stay in their band
        assert all(stepped[row] in site.grids[row] and stepped[row] >= min(aimed[row], site.floors[row]) for row in rows)
    far, moves = site.polish(aimed, priority, 0.01, 0.02)                       # out of reach: closer, never landed
    assert two_budget._miss(site.pm.kept(far), 0.01, 0.02) <= two_budget._miss(params, 0.01, 0.02)
    assert site.fm.kept(far) >= min(flops, 0.44) - 1e-9
    no_grid = two_budget._Site(env, model, 0.45)
    no_grid.grids = None
    assert no_grid.polish(aimed, priority, params + 0.01, params + 0.02) == (aimed, 0)


# ------------------------------------------------------------------ the walk's measure (NetworkEnv's and the runner's hooks)


def test_walk_kept_is_the_larger_of_the_two_budgets_on_the_flops_scale(monkeypatch):
    env = types.SimpleNamespace(target_keep=0.2, selected_net_path="net.pt", _alloc_walk={"net.pt": {"both": {"cap": 0.1}}},
                                preview_param_ratio=lambda rate: 0.3 * rate)
    assert two_budget.cap(env) is None and two_budget.walk_kept(env, 0.19, 0.5) == 0.19      # flag off: the FLOPs alone
    assert two_budget.walk_preview(env, min) is min
    monkeypatch.setenv("SPECTRA_ALLOC_BUDGET", "both")
    assert two_budget.cap(env) == 0.1
    assert two_budget.walk_kept(env, 0.19, 0.12) == pytest.approx(0.24)     # the params are over their cap: above F
    assert two_budget.walk_kept(env, 0.19, 0.10) == pytest.approx(0.20)     # both met: at F
    assert two_budget.walk_kept(env, 0.21, 0.05) == pytest.approx(0.21)     # the FLOPs are over
    assert two_budget.walk_kept(env, 0.15, 0.05) == pytest.approx(0.15)
    preview = two_budget.walk_preview(env, lambda rate: 0.5 * rate)
    assert preview(0.4) == pytest.approx(max(0.2, 0.2 * 0.12 / 0.1)) and preview(0.2) == pytest.approx(0.12)
    assert two_budget.capture(env, {"flop": 0.19, "param": 0.12})["both"] == pytest.approx(0.24)
    # before a plan exists the cap is P itself; a walk without a fixed target has none
    bare = types.SimpleNamespace(target_keep=0.2, selected_net_path="other.pt", _alloc_walk={})
    monkeypatch.setenv("SPECTRA_ALLOC_PARAMS_TARGET", "0.4")
    assert two_budget.cap(bare) == 0.4 and two_budget.walk_kept(bare, 0.19, 0.5) == pytest.approx(0.25)
    bare.target_keep = None
    assert two_budget.cap(bare) is None
    # the landing check is a report: when it cannot be made it says so and returns, and the recovery goes on
    lines = []
    monkeypatch.setattr(utils, "print_flush", lambda s, *a, **k: lines.append(str(s)))
    assert two_budget.landing(bare, "/zoo/x.pt", []) is None
    assert len(lines) == 1 and lines[0].startswith("[alloc] both: landing check unavailable for x.pt (TypeError")


def test_the_env_reads_its_flops_target_from_the_both_size_point(monkeypatch):
    env = NetworkEnv.__new__(NetworkEnv)
    env.mode = EVAL_TEST
    monkeypatch.setenv("SPECTRA_FIXED_TARGET_METRIC", "flop")
    monkeypatch.setenv("SPECTRA_EVAL_SIZE_POINTS", "both:0.2,0.15")
    assert env._episode_target() == pytest.approx(0.2)
    monkeypatch.setenv("SPECTRA_EVAL_SIZE_POINTS", "flop:0.45,0.3")
    assert env._episode_target() == pytest.approx(0.3)                      # as before
    monkeypatch.setenv("SPECTRA_FIXED_TARGET_METRIC", "param")
    monkeypatch.setenv("SPECTRA_EVAL_SIZE_POINTS", "both:0.2,0.15")
    assert env._episode_target() == pytest.approx(0.6)                      # a params walk: the pair names no params target


def test_the_env_softens_the_last_cut_onto_both_budgets_and_ends_only_under_both(monkeypatch):
    monkeypatch.setenv("SPECTRA_FIXED_TARGET", "1")
    monkeypatch.setenv("SPECTRA_FIXED_TARGET_METRIC", "flop")

    def fresh():
        model = copy.deepcopy(_model("rnd8"))
        env, _seen = _target_env(model, target=1.0, accs=[0.80, 0.80, 0.80])
        env.original_flops = utils.calc_flops(model, SHAPE)
        mwr = ModelWithRows(model)
        layer = next(i for i, layer in enumerate(mwr.all_layers) if layer is model.layer3[0].conv1)
        env.row_idx = next(row for row, main in mwr.row_to_main_layer.items() if main == layer) + 1
        return env

    env = fresh()
    half_p, half_f = env.preview_param_ratio(0.5), env.preview_flops_ratio(0.5)
    target = 0.5 * (1.0 + half_f)                               # a 0.5 cut of this group passes it in FLOPs
    env.target_keep = target
    rate_flops, landed = env._land_on_target(0.5)               # flag off: softened onto the FLOPs target alone
    assert 0.5 < rate_flops < 1.0 and landed <= target + 1e-9
    monkeypatch.setenv("SPECTRA_ALLOC_BUDGET", "both")
    cap = half_p + 0.25 * (env.preview_param_ratio(rate_flops) - half_p)      # between the full cut's and the softened one's
    env._alloc_walk = {env.selected_net_path: {"both": {"cap": cap}}}
    rate, landed = env._land_on_target(0.5)
    assert 0.5 <= rate < rate_flops and landed <= target + 1e-9             # a deeper cut: the params must arrive too
    assert env.preview_param_ratio(rate) <= cap + 1e-9 and env.preview_flops_ratio(rate) <= target + 1e-9
    assert env.preview_param_ratio(min(rate_flops, rate + 1.0 / 512)) > cap or rate + 1.0 / 512 > rate_flops   # the mildest
    _, _, done = env.step(0.5)
    assert done and env.param_ratio() <= cap + 1e-9 and env.flops_ratio() <= target + 1e-9
    # a params cap this cut cannot reach: no softening, and the walk goes on under the FLOPs target
    env = fresh()
    env.target_keep = target
    env._alloc_walk = {env.selected_net_path: {"both": {"cap": 0.5 * half_p}}}
    assert env._land_on_target(0.5) == (0.5, None)
    _, _, done = env.step(0.5)
    assert not done and env.flops_ratio() <= target and env.param_ratio() > 0.5 * half_p
    point = runner._traj_capture(env, 0, 0.5, 0.5, 0.6)
    assert point["both"] == pytest.approx(target * point["param"] / (0.5 * half_p)) and point["both"] > target
    assert not fortify.size_point_reached(point, "both", (target, 0.5 * half_p))
    monkeypatch.delenv("SPECTRA_ALLOC_BUDGET")
    assert "both" not in runner._traj_capture(env, 0, 0.5, 0.5, 0.6)        # flag off: the point is as before


# ------------------------------------------------------------------ flag off: an untouched tree


_DRIVER = r'''
import copy, hashlib, json, os, re, sys, types
from pathlib import Path
tree, part, out_path, work = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
sys.path.insert(0, tree)
os.chdir(str(work))                                     # nothing is written into either tree
for key in list(os.environ):
    if key.startswith("SPECTRA_"):
        del os.environ[key]
import torch
torch.set_num_threads(2)
from tests.test_pruning import _init_static_conf
_init_static_conf()
from src import alloc_walk, fortify, plan_agent, state_dump
import src.channel_groups as channel_groups
import src.group_sensitivity as group_sensitivity
import src.run_recorder as recorder
import src.utils as utils
from NetworkFeatureExtraction.src.ModelWithRows import ModelWithRows
from spectra_models_instantiation import thin_res_net
from tests.test_plan_agent import V10_FLAGS, _loader, _randomize_norms, toy_state

SHAPE, RATES = (3, 32, 32), {0: 1.0, 1: 0.9, 2: 0.8, 3: 0.7, 4: 0.6}
CELL = {"SPECTRA_FIXED_TARGET": "1", "SPECTRA_GROUP_ONCE_PER_PASS": "1", "SPECTRA_ALLOC_GRID_ROUND": "1",
        "SPECTRA_PLAN_MIN_WIDTH": "walk", "SPECTRA_EVAL_POLICY": "alloc"}
BUDGETS = {"params": ({}, 0.5), "flops": ({"SPECTRA_ALLOC_BUDGET": "flops", "SPECTRA_FIXED_TARGET_METRIC": "flop"}, 0.3)}
lines, records = [], []
utils.print_flush = lambda s, *a, **k: lines.append(re.sub(r"\bin [0-9.]+ ?s\b", "in <t>s", str(s)))   # no wall times


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items() if "seconds" not in str(k) and "minutes" not in str(k)}
    if isinstance(value, (list, tuple, set)):
        return [clean(v) for v in value]
    if isinstance(value, float) and value != value:
        return "nan"
    return value if isinstance(value, (int, float, str, bool, type(None))) else str(value)


recorder.record = lambda event, **k: records.append([event, clean(k)])
torch.manual_seed(0)
origin = thin_res_net.resnet20(num_classes=100, large_input=False, width=8).eval()
_randomize_norms(origin)


def flags(extra):
    for key in list(os.environ):
        if key.startswith("SPECTRA_"):
            del os.environ[key]
    os.environ.update({**CELL, **extra})
    del lines[:]
    del records[:]


def rng():
    return hashlib.sha1(torch.get_rng_state().numpy().tobytes()).hexdigest()


def plan(extra, point, env=None):
    flags(extra)
    if env is None:
        env = types.SimpleNamespace(selected_net_path="/zoo/rnd8.pt", current_model=copy.deepcopy(origin),
                                    target_keep=point, train_loader=_loader(seed=1, shuffle=False),
                                    _input_shape=lambda: SHAPE,
                                    conf=types.SimpleNamespace(device="cpu", compression_rates_dict=RATES, passes=6))
    torch.manual_seed(0)
    entry = alloc_walk._state(env)
    return {"widths": sorted([int(r), int(w)] for r, w in entry["widths"].items()), "keys": sorted(entry),
            "lines": list(lines), "records": json.loads(json.dumps(records)), "rng": rng()}


out = {}
RULES = {"rules_a": ("uniform", "sens", "sample"), "rules_b": ("sens_cost", "sens_cost_at", "inner"),
         "rules_c": ("sens_thresh", "sens_curve"), "rules_d": ("global_mag", "lamp")}
if part in RULES:
    for kind in RULES[part]:
        for name, (extra, point) in BUDGETS.items():
            out[f"{kind}/{name}"] = plan({**extra, "SPECTRA_ALLOC_KIND": kind}, point)
    for raw in ("flop:0.45,0.2", "param:0.6", "params:0.3,0.8"):
        os.environ["SPECTRA_EVAL_SIZE_POINTS"] = raw
        points = fortify.eval_size_points()
        out[f"points/{raw}"] = [[k, t, fortify.size_point_label(k, t)] for k, t in points]
        trail = [{"step": i, "param": 1.0 - 0.1 * i, "flop": 1.0 - 0.12 * i} for i in range(9)]
        out[f"select/{raw}"] = fortify.select_size_points(trail, points)
elif part == "agents":
    from tests.test_plan_menu import MENU_FLAG, MENU_META, RESIDUAL_META, _hot_policy, _save
    mwr = ModelWithRows(origin)
    groups = channel_groups.build_channel_groups(origin)
    tokens = toy_state(len(state_dump.token_rows(mwr, groups, group_sensitivity.group_plan(mwr, groups))))
    state_dump.encode_origin = lambda env, m, g: dict(tokens)
    def scored(seed):
        policy = plan_agent.PlanPolicy(63)
        with torch.no_grad():
            policy.head.weight.normal_(std=0.5, generator=torch.Generator().manual_seed(seed))
        return policy

    paths = {"plain": (_save(work, scored(3), "plain"), {}),
             "residual": (_save(work, scored(4), "residual", **RESIDUAL_META), {}),
             "menu": (_save(work, _hot_policy(), "menu", **RESIDUAL_META, **MENU_META), {"SPECTRA_PLAN_MENU": MENU_FLAG})}
    for agent, (path, more) in paths.items():
        for name, (extra, point) in BUDGETS.items():
            env = types.SimpleNamespace(
                selected_net_path="/zoo/rnd8.pt", current_model=copy.deepcopy(origin), target_keep=point,
                train_loader=_loader(seed=1, shuffle=False), val_loader=_loader(seed=2, shuffle=False),
                _input_shape=lambda: SHAPE, _dependency_groups=lambda m: channel_groups.build_channel_groups(m.model),
                create_learning_handler=None, reset=lambda **kw: dict(tokens),
                conf=types.SimpleNamespace(device="cpu", compression_rates_dict=RATES, passes=6))
            out[f"{agent}/{name}"] = plan({**V10_FLAGS, **extra, **more, "SPECTRA_ALLOC_KIND": "agent",
                                           "SPECTRA_PLAN_AGENT": path}, point, env)
else:
    import a2c_agent_reinforce_runner as runner
    from tests.test_v10_fixed_target import _target_env
    for name, (extra, point) in BUDGETS.items():
        kind = "flop" if name == "flops" else "param"
        flags({**extra, "SPECTRA_ALLOC_KIND": "sens", "SPECTRA_EVAL_SIZE_POINTS": f"{kind}:{point:g},0.6"})
        torch.manual_seed(1)
        model = copy.deepcopy(origin)
        env, _seen = _target_env(model, target=point, accs=[0.9] * 700, passes=6)
        del env._register_group_lock
        env.conf.compression_rates_dict = RATES
        env.original_flops = utils.calc_flops(model, SHAPE)
        env.data_dict = {env.selected_net_path: (copy.deepcopy(origin), None)}
        size_points = fortify.eval_size_points()
        points, candidates, done, steps = [runner._traj_capture(env, -1, 1.0, 0.5, 0.6)], {}, False, 0
        while not done and steps < 600:
            legal = env.legal_action_mask(device="cpu")
            pick = int(alloc_walk.action(env, legal, RATES, "cpu").item())
            _, _, done = env.step(RATES[pick])
            if RATES[pick] < 1.0:
                points.append(runner._traj_capture(env, steps, RATES[pick], 0.5, 0.6))
                runner._keep_final_ft_candidates(env, points[-1], candidates, size_points, 10.0)
            steps += 1
        sized = fortify.select_size_points(points, size_points)
        out[f"walk/{name}"] = {
            "done": done, "steps": steps, "points": points, "lines": list(lines),
            "records": json.loads(json.dumps(records)), "digest": alloc_walk.state_digest(env.current_model),
            "sized": {label: (None if p is None else p["step"]) for label, p in sized.items()},
            "candidates": {label: [c["point"]["step"], alloc_walk.state_digest(c["model"])]
                           for label, c in sorted(candidates.items())}, "rng": rng()}
out["two_budget_loaded"] = "src.two_budget" in sys.modules
out["src"] = os.path.realpath(os.path.dirname(alloc_walk.__file__))
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(out, fh)
'''


@pytest.mark.parametrize("part", ["rules_a", "rules_b", "rules_c", "rules_d", "agents", "walk"])
def test_flag_off_matches_an_untouched_tree(tmp_path, part):
    """Every plan (ten rule kinds and three frozen agents, both budgets), its lines, records and RNG state, the size
    points, and one walk per budget with its trajectory points and kept candidates: this tree with every two-budget
    flag unset against an untouched tree, each in its own interpreter (only read: nothing is written there)."""
    if not os.path.isdir(os.path.join(BASELINE, "src")) or os.path.exists(os.path.join(BASELINE, "src", "two_budget.py")):
        pytest.skip(f"no untouched tree at {BASELINE} (set TWO_BUDGET_BASELINE_TREE)")
    driver = tmp_path / "driver.py"
    driver.write_text(_DRIVER, encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if not key.startswith("SPECTRA_")}
    env.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1")   # the other tree is only read
    jobs = []
    for name, tree in (("new", str(ROOT)), ("old", BASELINE)):
        work = tmp_path / name
        work.mkdir()
        jobs.append((name, subprocess.Popen([sys.executable, str(driver), tree, part, str(tmp_path / f"{name}.json"),
                                             str(work)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)))
    for name, job in jobs:
        text, _ = job.communicate(timeout=300)
        assert job.returncode == 0, f"{name}: {text.decode(errors='replace')[-3000:]}"
    new = json.loads((tmp_path / "new.json").read_text(encoding="utf-8"))
    old = json.loads((tmp_path / "old.json").read_text(encoding="utf-8"))
    assert new.pop("two_budget_loaded") is False and old.pop("two_budget_loaded") is False    # never imported
    assert new.pop("src") == os.path.realpath(str(ROOT / "src"))                # each interpreter ran its own tree
    assert old.pop("src") == os.path.realpath(os.path.join(BASELINE, "src"))
    assert sorted(new) == sorted(old) and len(new) >= 2
    for key in sorted(new):
        if not (isinstance(new[key], dict) and isinstance(old[key], dict)):
            assert new[key] == old[key], key
            continue
        for field in sorted(set(new[key]) | set(old[key])):
            ours, theirs = new[key].get(field), old[key].get(field)
            if field == "lines" and ours != theirs:
                at = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
                pytest.fail(f"{key}: line {at} of {len(ours)} / {len(theirs)} differs: {ours[at:at + 1]} != {theirs[at:at + 1]}")
            assert ours == theirs, f"{key}/{field}"


def test_flag_off_no_plan_carries_a_second_budget():
    one = _plan_only("rnd8", _one(0.3, "sens_cost"), 0.3)
    assert "both" not in one.entry and not any("[alloc] both" in line for line in one.lines)
    events = dict(one.records)
    assert sorted(events) == ["alloc_grid_round", "alloc_plan"] and "both" not in events["alloc_plan"]
    assert events["alloc_plan"]["budget"] == "flops"
    info = {"kind": "sens", "sens": {1: 0.1, 2: 0.4}, "alpha": 0.5}
    assert alloc_walk.grid_priority(info, [1, 2]) == alloc_walk.weights("sens", {1: 0.1, 2: 0.4}, 0.5)
    tilted = dict(info, both={"weights": {1: 3.0, 2: 0.5}})
    assert alloc_walk.grid_priority(tilted, [1, 2]) == {1: 3.0, 2: 0.5}       # a tilted plan steps by its own weights
    assert alloc_walk.grid_priority(dict(info, both={"weights": None}), [1, 2]) == alloc_walk.grid_priority(info, [1, 2])


# ------------------------------------------------------------------ real checkpoints: the plan


BOTH_CASES = ([("r20w8", kind_name, point, side) for kind_name in ("sens_cost", "sens_thresh") for point in (0.20, 0.45)
               for side in (-1, 1)]
              + [("mb075", kind_name, point, side) for kind_name in ("sens_cost", "sens_thresh")
                 for point, side in ((0.20, -1), (0.45, 1))]
              + [("v16", "sens_cost", 0.20, 1), ("v16", "sens_cost", 0.45, 1)])    # alone it keeps too little to go under
ALONE_CASES = sorted({case[:3] for case in BOTH_CASES})


def _offset(point):
    return 0.04 if point < 0.3 else 0.06


@pytest.mark.parametrize("net,keep", [("mb075", keep) for keep in (0.5, 0.75, 0.25, 0.1)] + [("v16", 0.5)])
def test_the_rules_measurement_on_a_big_real_checkpoint(net, keep):
    """One keep's probes of a big network (every group cut alone: its loss rise and what the cut saves), which the
    plans below read back. Measured apart, so that no test here holds more than one landing."""
    sens, base, raw = _probes(net, keep)
    assert len(sens) == len(raw) == len(_plan(_model(net))) and math.isfinite(base)
    assert all(math.isfinite(rise) for rise in sens.values())
    assert all(params > 0 and flops > 0 for params, flops in raw.values())      # every cut narrows its group


@pytest.mark.parametrize("net,kind_name,point", ALONE_CASES)
def test_a_rule_alone_lands_its_flops_on_a_real_checkpoint(net, kind_name, point):
    """The single-budget cell: what the both tests start from (and what they must not change with the flag off)."""
    one = _alone(net, kind_name, point)
    assert "both" not in one.entry and not any("[alloc] both" in line for line in one.lines)
    assert point - TOL - 1e-9 <= one.flops <= point + 1e-9      # the grid rounding leaves the FLOPs in the band under F
    assert 0.0 < one.params < 1.0
    print(f"[two-budget] {net} {kind_name} alone at FLOPs {point:g}: the plan the walk aims at keeps params "
          f"x{one.params:.4f} FLOPs x{one.flops:.4f}")


@pytest.mark.parametrize("net,kind_name,point,side", BOTH_CASES)
def test_both_lands_the_plan_under_each_target_on_a_real_checkpoint(net, kind_name, point, side):
    model, one = _model(net), _alone(net, kind_name, point)
    target = round(one.params + side * _offset(point), 3)       # below, or above, what the rule keeps alone
    two = _plan_only(net, _two(point, target, kind_name), point)
    both = two.entry["both"]
    params, flops = _sizes(model, two.entry["widths"])          # an independent real cut of the plan the walk aims at
    assert both["feasible"] and (both["params"], both["flops"]) == (params, flops)
    assert target - TOL - 1e-9 <= params <= target + 1e-9 and point - TOL - 1e-9 <= flops <= point + 1e-9
    assert both["theta"] != 0.0 and (both["theta"] > 0) == (side < 0)       # P below: parameter-heavy groups cut harder
    assert abs(both["theta"]) <= two_budget.SCAN[-1] and both["cap"] == pytest.approx(target)
    assert two.entry["widths"] != one.entry["widths"]
    line = _both_line(two.lines)
    assert "INFEASIBLE" not in line and "WARNING" not in line and f"theta={both['theta']:+.4f}" in line
    assert f"FLOPs x{flops:.4f} (target x{point:.3f}) and params x{params:.4f} (target x{target:.3f})" in line
    assert f"untilted the plan keeps params x{one.params:.4f}" in line
    events = dict(two.records)
    record, in_plan = events["alloc_both"], events["alloc_plan"]["both"]
    assert record["feasible"] and record["match"] and record["theta"] == both["theta"] and record["cap"] == both["cap"]
    assert record["alone"] == {"params": one.params, "flops": one.flops}    # the same rule, the same plan at θ = 0
    assert record["real_plans"] >= 2 and record["model_plans"] >= 2 and record["bound"] == two_budget.SCAN[-1]
    assert all("d" in row and row["weight"] > 0 for row in record["rows"].values())
    assert (in_plan["flops_target"], in_plan["params_target"], in_plan["theta"]) == (point, target, both["theta"])
    assert in_plan["feasible"] and in_plan["why"] is None and in_plan["knob"] > 0
    assert (in_plan["params"], in_plan["flops"]) == (params, flops)
    assert events["alloc_plan"]["budget"] == "flops" and events["alloc_plan"]["kind"] == kind_name
    stepped = record["polished"]                                # groups moved on the grid after the search (thin nets)
    assert in_plan["polished"] == stepped and ("stepped on the walk's grid" in line) == (stepped > 0)
    grid = two.entry["grid"]["targets"]
    assert grid == {row: two.entry["widths"][row] for row in grid}          # the grid watch follows the plan walked
    if not stepped:
        assert events["alloc_grid_round"]["kept"] == pytest.approx(flops)   # the rounding the search measured


@pytest.mark.parametrize("net,kind_name,point", [("r20w8", "sens_cost", 0.20), ("r20w8", "sens_thresh", 0.45),
                                                 ("mb075", "sens_cost", 0.45)])
def test_theta_zero_is_the_single_budget_plan_exactly(net, kind_name, point):
    one = _alone(net, kind_name, point)
    target = round(one.params + 0.004, 4)                       # the rule's own params lie in the band under it
    two = _plan_only(net, _two(point, target, kind_name), point)
    both = two.entry["both"]
    assert both["theta"] == 0.0 and both["feasible"] and both["cap"] == pytest.approx(target)
    assert two.entry["widths"] == one.entry["widths"]
    assert _equal(two.rng, one.rng)                             # the generators as the rule alone leaves them
    assert [line for line in two.lines if not line.startswith("[alloc] both:")] == one.lines
    assert f"theta=0 (the {kind_name} plan as it is)" in _both_line(two.lines)
    events, alone = dict(two.records), dict(one.records)
    in_plan = events["alloc_plan"].pop("both")
    assert in_plan["theta"] == 0.0 and in_plan["knob"] is None and in_plan["feasible"]
    assert events["alloc_plan"] == alone["alloc_plan"] and events["alloc_grid_round"] == alone["alloc_grid_round"]
    assert events["alloc_both"]["real_plans"] == 1 and events["alloc_both"]["model_plans"] == 0


@pytest.mark.parametrize("target,why", [(0.02, "low"), (0.80, "high")])
def test_a_params_target_out_of_reach_lands_the_flops_and_the_closest_params_and_says_infeasible(target, why):
    net, kind_name, point = "r20w8", "sens_cost", 0.20
    model, one = _model(net), _alone(net, kind_name, point)
    two = _plan_only(net, _two(point, target, kind_name), point)
    both = two.entry["both"]
    params, flops = _sizes(model, two.entry["widths"])
    assert not both["feasible"] and both["why"] == why and (both["params"], both["flops"]) == (params, flops)
    assert point - TOL - 1e-9 <= flops <= point + 1e-9          # the FLOPs still land
    if why == "low":                                            # the tilt went as far as it reaches, and stopped above P
        assert both["theta"] > 0 and target < params < one.params and both["cap"] == params
    else:
        assert both["theta"] < 0 and one.params < params < target - TOL and both["cap"] == pytest.approx(target)
    line = _both_line(two.lines)
    assert line.startswith(f"[alloc] both: INFEASIBLE {net}.pt {kind_name}: the params target x{target:.3f} at FLOPs x0.200 is")
    assert ("below" if why == "low" else "above") + " what theta in [-4, 4] reaches" in line
    assert f"gap {params - target:+.4f}" in line and f"theta={both['theta']:+.4f}" in line
    events = dict(two.records)
    assert not events["alloc_both"]["feasible"] and events["alloc_both"]["why"] == why
    assert events["alloc_both"]["gap"] == pytest.approx(params - target)
    assert not events["alloc_plan"]["both"]["feasible"] and events["alloc_plan"]["both"]["why"] == why


def test_uniform_has_one_knob_and_is_reported_where_it_falls():
    net, point = "r20w8", 0.20
    one = _alone(net, "uniform", point)
    for target in (round(one.params - 0.05, 3), round(one.params + 0.05, 3)):
        two = _plan_only(net, _two(point, target, "uniform"), point)
        both = two.entry["both"]
        assert two.entry["widths"] == one.entry["widths"] and both["theta"] == 0.0     # never tilted
        assert (both["params"], both["flops"]) == (one.params, one.flops)
        assert not both["feasible"] and both["why"] == "one knob" and both["cap"] == max(target, one.params)
        line = _both_line(two.lines)
        assert "uniform has one size knob and is not tilted" in line and "INFEASIBLE" not in line
        assert f"params x{one.params:.4f} (target x{target:.3f})" in line
        assert dict(two.records)["alloc_both"]["tilted"] is False


def test_without_the_grid_rounding_the_plan_undershoots_both_targets_alike():
    net, kind_name, point = "r20w8", "sens_cost", 0.45
    model = _model(net)
    alone_params, _alone_flops = _sizes(model, _rule_plan(net, kind_name, point)[0])    # the one-shot plan, F less 0.02
    target = round(alone_params - 0.04, 3)                      # the plan is to keep 0.02 less than this: 0.06 under the rule's
    two = _plan_only(net, {**_two(point, target, kind_name), "SPECTRA_ALLOC_GRID_ROUND": "0"}, point)
    both, record = two.entry["both"], dict(two.records)["alloc_both"]
    params, flops = _sizes(model, two.entry["widths"])
    assert both["feasible"] and both["theta"] > 0 and "alloc_grid_round" not in dict(two.records)
    assert not record["grid"] and record["polished"] == 0 and record["band"] == pytest.approx([target - 0.025, target - 0.015])
    assert target - 0.025 - 1e-9 <= params <= target - 0.015 + 1e-9             # the undershoot, on the params too
    assert abs(flops - (point - 0.02)) <= 0.01 and (both["params"], both["flops"]) == (params, flops)
    assert both["cap"] == pytest.approx(target)                 # and the walk still ends at or below P


def test_a_job_the_landing_does_not_cover_is_refused_before_anything_is_measured(monkeypatch):
    net, point = "rnd8", 0.3

    def refused(flags, match, target=point):
        with pytest.MonkeyPatch.context() as mp:
            _flags(mp, flags)
            mp.setattr(alloc_walk, "plan_targets", lambda *a, **k: pytest.fail("planned before the refusal"))
            mp.setattr(group_sensitivity, "calibration_batches", lambda *a, **k: pytest.fail("read before the refusal"))
            env = types.SimpleNamespace(selected_net_path="/zoo/x.pt", current_model=copy.deepcopy(_model(net)),
                                        target_keep=target, train_loader=None, _input_shape=lambda: SHAPE,
                                        conf=types.SimpleNamespace(device="cpu", compression_rates_dict=RATES, passes=6))
            with pytest.raises(ValueError, match=match):
                alloc_walk._state(env)

    good = _two(point, 0.25, "sens")
    for kind_name in ("inner", "sample", "sens_curve", "sens_cost_at", "global_mag", "lamp", "fallback", "randbest", "amc",
                      "tilt"):
        refused({**good, "SPECTRA_ALLOC_KIND": kind_name}, "does not cover SPECTRA_ALLOC_KIND")
    refused({**good, "SPECTRA_FIXED_TARGET_METRIC": "param"}, "SPECTRA_FIXED_TARGET_METRIC=flop")
    refused(good, "SPECTRA_FIXED_TARGET_METRIC=flop", target=None)
    refused({**good, "SPECTRA_EVAL_SIZE_MATCH": "flop:0.3"}, "SPECTRA_EVAL_SIZE_MATCH ends the walk")
    refused({**good, "SPECTRA_EVAL_SIZE_POINTS": "flop:0.3"}, "reads one budget")
    refused({**good, "SPECTRA_EVAL_SIZE_POINTS": "both:0.4,0.25"}, "not at the walk's FLOPs target")
    refused({**good, "SPECTRA_ALLOC_PARAMS_TARGET": "0.26"}, "name two params targets")
    bare = {key: value for key, value in good.items() if key not in ("SPECTRA_ALLOC_PARAMS_TARGET", "SPECTRA_EVAL_SIZE_POINTS")}
    refused(bare, "needs SPECTRA_ALLOC_PARAMS_TARGET")


# ------------------------------------------------------------------ real checkpoints: the walk


@pytest.mark.parametrize("kind_name,side", [("sens_cost", -1), ("sens_cost", 1), ("sens_thresh", -1)])
def test_the_walk_ends_at_or_below_both_targets_within_the_realizable_tolerance(kind_name, side):
    net, point = "r20w8", 0.20
    one = _alone(net, kind_name, point)
    target = round(one.params + side * _offset(point), 3)
    walk = _walk(net, _two(point, target, kind_name), point)
    assert walk.done and walk.entry["both"]["feasible"]
    assert point - TOL - 1e-9 <= walk.flop <= point + 1e-9 and target - TOL - 1e-9 <= walk.param <= target + 1e-9
    assert not walk.entry["fallback"] and not any("strongest legal cut" in line for line in walk.lines)
    label = fortify.size_point_label("both", (point, target))
    assert label.startswith("size_both0.20_0.") and walk.sized == {label: walk.points[-1]}
    assert walk.points[-1]["both"] <= point + 1e-12 and all(p["both"] > point + 1e-12 for p in walk.points[:-1])
    assert (walk.points[-1]["param"], walk.points[-1]["flop"]) == (walk.param, walk.flop)
    assert walk.candidates[label]["point"]["step"] == walk.points[-1]["step"]          # kept for the recovery
    assert alloc_walk.state_digest(walk.candidates[label]["model"]) == walk.digest
    assert fortify.both_targets(label) == {}                    # outside the job's flags the label names nothing
    assert walk.landed["landed"] and walk.landed["within"] and walk.landed["reasons"] == []
    assert (walk.landed["flop"], walk.landed["param"]) == (walk.flop, walk.param)
    line = [x for x in walk.lines if x.startswith("[alloc] both:") and " landed at step " in x]
    assert len(line) == 1 and line[0].endswith("within 0.01 of both") and "OFF TARGET" not in line[0]
    assert dict(walk.records)["alloc_both_landing"]["within"] is True
    assert sum(x.startswith("fixed target: episode ends at") for x in walk.lines) == 1


def test_a_walk_whose_params_target_does_not_bind_is_the_single_budget_walk():
    net, kind_name, point = "r20w8", "sens_cost", 0.20
    one, single = _alone(net, kind_name, point), _walk(net, _one(point, kind_name), point)
    assert single.done and "both" not in single.entry and single.landed is None
    assert all("both" not in p for p in single.points) and list(single.sized) == ["size_flop0.20"]
    target = round(max(single.param, one.params) + 0.002, 4)    # above where the FLOPs-only walk lands
    if not target - TOL <= one.params:
        pytest.skip("the FLOPs-only walk stops more than the band above its plan's params on this network")
    double = _walk(net, _two(point, target, kind_name), point)
    assert double.entry["both"]["theta"] == 0.0 and double.entry["widths"] == single.entry["widths"]
    assert double.digest == single.digest and double.steps == single.steps
    assert (double.param, double.flop) == (single.param, single.flop) and double.landed["within"]


def test_an_infeasible_plan_walks_to_its_own_params_without_the_stall_fallback():
    net, kind_name, point, target = "r20w8", "sens_cost", 0.20, 0.02
    walk = _walk(net, _two(point, target, kind_name), point)
    both = walk.entry["both"]
    assert walk.done and not both["feasible"] and both["why"] == "low" and both["cap"] == both["params"] > target
    assert walk.param == pytest.approx(both["params"]) and point - TOL - 1e-9 <= walk.flop <= point + 1e-9
    assert not walk.entry["fallback"] and not any("strongest legal cut" in line for line in walk.lines)
    label = fortify.size_point_label("both", (point, target))
    assert walk.sized[label] is walk.points[-1] and label in walk.candidates          # it still yields its candidate
    assert walk.landed["landed"] and not walk.landed["within"]
    assert any("INFEASIBLE (low" in reason for reason in walk.landed["reasons"])
    line = [x for x in walk.lines if x.startswith("[alloc] both: OFF TARGET")]
    assert len(line) == 1 and f"params x{walk.param:.4f} (target x{target:.3f}" in line[0]


def test_a_saved_plan_replayed_as_widths_lands_on_the_same_network(tmp_path):
    net, kind_name, point = "r20w8", "sens_thresh", 0.20
    one = _alone(net, kind_name, point)
    target = round(one.params - _offset(point), 3)
    flags = _two(point, target, kind_name)
    walk = _walk(net, flags, point)
    label = fortify.size_point_label("both", (point, target))
    with pytest.MonkeyPatch.context() as mp:
        _flags(mp, flags)
        mp.setattr(utils, "print_flush", lambda *a, **k: None)
        meta = alloc_walk.save_widths(walk.env, walk.env.selected_net_path, label, walk.candidates[label], str(tmp_path))
    assert meta is not None and meta["label"] == label and meta["budget"] == "flops" and meta["kind"] == kind_name
    assert meta["both"]["params_target"] == pytest.approx(target) and meta["both"]["theta"] == walk.entry["both"]["theta"]
    assert meta["both"]["cap"] == walk.entry["both"]["cap"] and meta["state_sha1"] == walk.digest
    table = tmp_path / meta["files"]["plan"]
    replay = _walk(net, {**flags, "SPECTRA_ALLOC_KIND": "widths", "SPECTRA_ALLOC_WIDTHS": str(table)}, point)
    assert replay.entry["widths"] == walk.entry["widths"]       # the same plan, with nothing rounded again
    again = replay.entry["both"]
    assert again["theta"] == 0.0 and again["cap"] == walk.entry["both"]["cap"] and again["params"] == walk.entry["both"]["params"]
    assert replay.done and replay.steps == walk.steps and replay.digest == walk.digest   # the same network, bit for bit
    assert (replay.param, replay.flop) == (walk.param, walk.flop) and replay.landed["within"]
    assert "widths replays a table and is not tilted" in _both_line(replay.lines)


# ------------------------------------------------------------------ the frozen plan agent under the same caps


@pytest.fixture
def agents(tmp_path, monkeypatch):
    """A plain, a residual and a menu policy far from their init, saved as frozen checkpoints, on one fake origin
    (a thin ResNet-20 of width 16 at random init with a toy state): ``{name: (flags, env maker)}``."""
    model = _model("rnd16")
    mwr = ModelWithRows(model)
    groups = channel_groups.build_channel_groups(model)
    tokens = toy_state(len(state_dump.token_rows(mwr, groups, group_sensitivity.group_plan(mwr, groups))))
    monkeypatch.setattr(state_dump, "encode_origin", lambda env, m, g: dict(tokens))
    paths = {"plain": (_save(tmp_path, _scored_policy(3), "plain", budget="flops"), {}),
             "residual": (_save(tmp_path, _scored_policy(4), "residual", budget="flops", **RESIDUAL_META), {}),
             "menu": (_save(tmp_path, _hot_policy(), "menu", budget="flops", **RESIDUAL_META, **MENU_META),
                      {"SPECTRA_PLAN_MENU": MENU_FLAG})}

    def env(point):
        return types.SimpleNamespace(
            selected_net_path="/zoo/rnd16.pt", current_model=copy.deepcopy(model), target_keep=point,
            train_loader=_loader(seed=1, shuffle=False), val_loader=_loader(seed=2, shuffle=False),
            _input_shape=lambda: SHAPE, _dependency_groups=lambda m: channel_groups.build_channel_groups(m.model),
            create_learning_handler=None, reset=lambda **kw: dict(tokens),
            conf=types.SimpleNamespace(device="cpu", compression_rates_dict=RATES, passes=6))

    return {name: ({**V10_FLAGS, **more, "SPECTRA_PLAN_AGENT": path}, env) for name, (path, more) in paths.items()}


@pytest.mark.parametrize("name", ["plain", "residual", "menu"])
def test_the_frozen_agent_lands_both_and_theta_zero_is_its_own_plan(agents, name):
    flags, env = agents[name]
    model, point = _model("rnd16"), 0.3
    one = _plan_only("rnd16", {**flags, **_one(point, "agent")}, point, stub=False, env=env(point))
    alone_params, alone_flops = _sizes(model, one.entry["widths"])
    assert "both" not in one.entry and point - TOL - 1e-9 <= alone_flops <= point + 1e-9
    same = _plan_only("rnd16", {**flags, **_two(point, round(alone_params + 0.004, 4), "agent")}, point, stub=False,
                      env=env(point))
    assert same.entry["both"]["theta"] == 0.0 and same.entry["widths"] == one.entry["widths"]   # the agent, unchanged
    assert _equal(same.rng, one.rng)
    assert [line for line in same.lines if not line.startswith("[alloc] both:")] == one.lines
    for side in (-1, 1):
        target = round(alone_params + side * 0.05, 3)
        two = _plan_only("rnd16", {**flags, **_two(point, target, "agent")}, point, stub=False, env=env(point))
        both = two.entry["both"]
        params, flops = _sizes(model, two.entry["widths"])
        assert both["feasible"] and (both["params"], both["flops"]) == (params, flops)
        assert target - TOL - 1e-9 <= params <= target + 1e-9 and point - TOL - 1e-9 <= flops <= point + 1e-9
        assert both["theta"] != 0.0 and (both["theta"] > 0) == (side < 0) and both["cap"] == pytest.approx(target)
        events = dict(two.records)
        assert events["alloc_plan"]["kind"] == "agent" and events["alloc_plan"]["both"]["theta"] == both["theta"]
        assert events["alloc_both"]["alone"]["params"] == alone_params and events["alloc_both"]["match"]
        line = _both_line(two.lines)
        assert f"agent plan keeps FLOPs x{flops:.4f} (target x{point:.3f}) and params x{params:.4f}" in line
        # the agent's own lines are the single-budget cell's: the same frozen policy, measured the same way
        agent_lines = [x for x in two.lines if x.startswith("[alloc] plan agent")]
        assert agent_lines == [x for x in one.lines if x.startswith("[alloc] plan agent")]
