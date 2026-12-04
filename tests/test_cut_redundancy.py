"""
``SPECTRA_CUT_IMPORTANCE=redundancy`` (default off): a data criterion for an evaluation's cuts that reads how well the
other channels of a coupled group predict a channel. CPU only, on tiny networks built here.

For each group, the values of its channels at the input of the first convolution that reads the whole group are
taken on calibration train batches (a forward pre-hook), their Gram matrix is formed (centred, ridge 1e-3 of the mean
variance) and channels are removed greedily, always the one with the smallest conditional variance given the rest
(``1 / P[j, j]`` of the inverse ``P``, downdated after each removal). A channel's score is its removal position, made
strictly positive so that a cut lands on L1's widths. ``alloc_walk.cut_to`` scores the network it copies once and keeps
the scores by module name; ``NetworkEnv.step`` scores the model it is about to cut. Unset, every call is as before.

    python -m pytest tests/test_cut_redundancy.py -v
"""

import copy
import os
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.test_cut_importance_data import (  # noqa: E402
    FLAG_PREFIXES, GapNet, TinyMobile, TinyRes, SHAPE, _batches, _conv1_row, _gap_batches, _key, _old_cut_to,
    _plan, _random, _same_state, _walk_rig, _walk_survivors)
from tests.test_v10_fixed_target import _target_env, _tiny_loader  # noqa: E402
from src import alloc_walk, fortify  # noqa: E402
import src.group_sensitivity as group_sensitivity  # noqa: E402
import src.pruning as pruning  # noqa: E402
import src.run_recorder as recorder  # noqa: E402
import src.utils as utils  # noqa: E402

FLAG = "SPECTRA_CUT_IMPORTANCE"
REDUND = "SPECTRA_CUT_REDUND_BATCHES"
RIG_SHAPE = (2, 6, 6)                                  # the input of the copy rig


def _reset():
    alloc_walk.bind_cut_calibration(None)
    pruning.unbind_scores()
    pruning._TAYLOR_SCORES.clear()
    pruning._MEASURED_SCORES.clear()
    pruning._MEASURED_STATE["bound"] = False
    pruning._REDUND_SCORES.clear()
    pruning._REDUND_STATE["bound"] = False


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith(FLAG_PREFIXES):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(recorder, "record", lambda *a, **k: None)
    monkeypatch.setattr(fortify, "_CUT_IMPORTANCE_ANNOUNCED", None)
    _reset()
    yield
    _reset()                                          # the bound batches and scores are process-wide


# ------------------------------------------------------------------ the copy rig


class CopyRig(nn.Module):
    """conv1 (4 filters) -> ReLU -> conv2 (the reader of conv1's group, 5 filters) -> pool -> classifier. conv2's group is
    read by the classifier alone, a Linear, so it has no full-width Conv2d reader."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 4, 1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(4, 5, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(5, 3)

    def forward(self, x):
        return self.fc(self.flatten(self.pool(self.conv2(self.relu(self.conv1(x))))))


def _copy_rig(scale=1.0):
    """Filter 0 reads input channel 0, filter 1 is an exact copy of it, filter 2 reads the independent input channel 1
    times ``scale``, filter 3 is all zeros. Without bias, so the copy is exact at the reader's input."""
    torch.manual_seed(0)
    model = CopyRig().eval()
    with torch.no_grad():
        model.conv1.weight.zero_()
        model.conv1.bias.zero_()
        model.conv1.weight[0, 0] = 1.0
        model.conv1.weight[1, 0] = 1.0
        model.conv1.weight[2, 1] = scale
    return model


def _noise(n=3, size=8, hw=6, seed=0):
    gen = torch.Generator().manual_seed(200 + seed)
    return [(torch.randn(size, 2, hw, hw, generator=gen), torch.randint(0, 3, (size,), generator=gen))
            for _ in range(n)]


def _conv1_group_row(model):
    for group, row in _plan(model):
        if _key(model, group) == ("conv1",):
            return group, row
    raise AssertionError("no group produced by conv1")


# ------------------------------------------------------------------ the reader and its keys


def test_the_reader_accepts_redundancy(monkeypatch):
    for raw in ("redundancy", " Redundancy ", "REDUNDANCY"):
        monkeypatch.setenv(FLAG, raw)
        assert fortify.cut_importance() == "redundancy"
    for raw in ("redundant", "redundancy2"):
        monkeypatch.setenv(FLAG, raw)
        with pytest.raises(ValueError):
            fortify.cut_importance()
    assert pruning.DATA_MODES == ("taylor", "measured", "redundancy") and pruning.GROUPED_MODES == ("measured", "redundancy")
    assert "redundancy" in pruning.IMPORTANCE_MODES
    assert pruning.normalize_importance_mode("Redundancy") == "redundancy"
    assert pruning.normalize_importance_mode("bogus") == "l1"          # the lenient reader is unchanged
    monkeypatch.setenv("SPECTRA_CUT_RANK", "redundancy")               # the walk's own ranking flag binds no scores
    with pytest.raises(ValueError, match="SPECTRA_CUT_IMPORTANCE=redundancy"):
        fortify.cut_rank()
    monkeypatch.setenv("SPECTRA_CUT_RANK", "measured")                 # as before
    with pytest.raises(ValueError, match="SPECTRA_CUT_IMPORTANCE=measured"):
        fortify.cut_rank()


def test_the_batch_key_validates_and_is_its_own(monkeypatch):
    assert fortify.cut_redund_batches() == 2
    assert fortify.cut_data_batches("redundancy") == (2, REDUND)
    assert fortify.cut_data_batches("taylor") == (4, "SPECTRA_CUT_CALIB_BATCHES")
    assert fortify.cut_data_batches("measured") == (2, "SPECTRA_CUT_MEASURED_BATCHES")
    monkeypatch.setenv(REDUND, " 5 ")
    assert fortify.cut_redund_batches() == 5 and fortify.cut_data_batches("redundancy") == (5, REDUND)
    assert fortify.cut_calib_batches() == 4 and fortify.cut_measured_batches() == 2      # the other keys are untouched
    for bad in ("0", "-2", "two", "1.5"):
        monkeypatch.setenv(REDUND, bad)
        with pytest.raises(ValueError, match=REDUND):
            fortify.cut_redund_batches()


def test_the_flag_is_announced_with_the_redundancy_batch_count(monkeypatch):
    lines = []
    monkeypatch.setenv(FLAG, "redundancy")
    monkeypatch.setenv(REDUND, "3")
    assert fortify.announce_cut_importance(lines.append) == "redundancy"
    assert fortify.announce_cut_importance(lines.append) == "redundancy"
    monkeypatch.setenv(FLAG, "measured")
    assert fortify.announce_cut_importance(lines.append) == "measured"
    assert lines == [
        "[eval] cut importance: redundancy (SPECTRA_CUT_IMPORTANCE), 3 calibration train batches "
        "(SPECTRA_CUT_REDUND_BATCHES)",
        "[eval] cut importance: measured (SPECTRA_CUT_IMPORTANCE), 2 calibration train batches "
        "(SPECTRA_CUT_MEASURED_BATCHES)"]


# ------------------------------------------------------------------ the elimination


def test_the_downdate_agrees_with_a_fresh_inverse_at_every_step():
    gen = torch.Generator().manual_seed(3)
    a = torch.randn(200, 12, generator=gen, dtype=torch.float64)
    a[:, 5] = 0.95 * a[:, 4] + 0.05 * a[:, 5]                                  # one nearly redundant pair
    gram = pruning._redundancy_gram(a)
    for refresh in (64, 3):                                                    # no refresh in 11 steps; one every 3
        trace = []
        order = pruning._redundancy_order(gram, range(12), refresh=refresh, trace=trace)
        assert sorted(order) == list(range(12)) and len(trace) == 11
        for remaining, inverse in trace:
            index = torch.tensor(remaining, dtype=torch.long)
            fresh = torch.linalg.inv(gram[index][:, index])
            assert torch.allclose(inverse, fresh, atol=1e-8, rtol=1e-8)
        left = list(range(12))                                                 # each removal is the smallest 1 / P[j, j]
        for channel in order[:-1]:
            index = torch.tensor(left, dtype=torch.long)
            cond = 1.0 / torch.diagonal(torch.linalg.inv(gram[index][:, index]))
            assert left[int(torch.argmin(cond))] == channel
            left.remove(channel)
        assert left == [order[-1]]
        assert order[0] in (4, 5)                                              # the near-copy goes first


def test_ties_go_to_the_smaller_l1_score_then_the_larger_index():
    eye = torch.eye(3, dtype=torch.float64)
    assert pruning._redundancy_order(eye, [0, 1, 2], tie=[0.3, 0.1, 0.2]) == [1, 2, 0]
    assert pruning._redundancy_order(eye, [0, 1, 2]) == [2, 1, 0]
    assert pruning._redundancy_order(eye, [0, 2]) == [2, 0]                    # a dead channel is not in the order
    assert pruning._redundancy_order(eye, [1]) == [1] and pruning._redundancy_order(eye, []) == []


def test_the_gram_is_centred_and_ridged():
    gen = torch.Generator().manual_seed(1)
    rows = torch.randn(50, 3, generator=gen, dtype=torch.float64) * torch.tensor([1.0, 2.0, 0.0], dtype=torch.float64) + 7.0
    gram = pruning._redundancy_gram(rows)
    centred = rows - rows.mean(dim=0, keepdim=True)
    plain = centred.t() @ centred / 50.0
    ridge = 1e-3 * float(torch.diagonal(plain).mean())
    assert torch.allclose(gram, plain + ridge * torch.eye(3, dtype=torch.float64), atol=1e-12)
    assert float(gram[2, 2]) == pytest.approx(ridge, abs=1e-12)                # a constant column: the ridge alone
    zero = pruning._redundancy_gram(torch.ones(4, 2, dtype=torch.float64))
    assert float(zero[0, 0]) == pytest.approx(1e-12) and float(zero[0, 1]) == 0.0


def test_rows_are_sampled_by_a_fixed_stride_at_the_readers_input():
    model = _copy_rig(2.0)
    x = torch.randn(8, 2, 24, 24)                                              # 4608 rows: over the cap of 4096
    rows, reason = pruning._reader_rows(model, model.conv2, [0, 1, 2, 3], [x, x])
    assert reason is None and rows.dtype == torch.float64 and tuple(rows.shape) == (2 * 2304, 4)
    seen = model.relu(model.conv1(x)).detach().permute(0, 2, 3, 1).reshape(-1, 4)[::2].double()
    assert torch.allclose(rows[:2304], seen, atol=1e-6) and torch.allclose(rows[2304:], seen, atol=1e-6)
    small, _ = pruning._reader_rows(model, model.conv2, [3, 0], [torch.randn(2, 2, 6, 6)])
    assert tuple(small.shape) == (72, 2)                                       # under the cap: every row, in this order
    assert len(model.conv2._forward_pre_hooks) == 0                            # the hook is gone
    stray = nn.Conv2d(4, 4, 1)                                                 # a reader the forward never reaches
    none, why = pruning._reader_rows(model, stray, [0, 1, 2, 3], [x])
    assert none is None and why == "the reader was not reached with the traced input" and not stray._forward_pre_hooks


# ------------------------------------------------------------------ the scores


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_a_copy_goes_first_and_an_all_zero_channel_scores_lowest(scale):
    model = _copy_rig(scale)
    model.train()
    model.relu.eval()                                                          # a mixed state, to be put back
    report = {}
    scores = pruning.redundancy_scores_by_name(model, _noise(3), layers=[model.conv1], report=report)
    assert set(scores) == {"conv1"} and report["unmeasured"] == []
    assert (report["groups"], report["channels"], report["batches"]) == (1, 3, 3)   # the all-zero channel: not scored
    raw = report["raw"][("conv1",)]
    assert float(raw[3]) == 0.0 and sorted(raw[:3].tolist()) == [1.0, 2.0, 3.0]
    assert min(float(raw[0]), float(raw[1])) == 1.0                            # one of the copies is removed first
    if scale == 2.0:
        assert float(raw[2]) == 3.0                                            # the independent channel survives
    vector = scores["conv1"]
    assert bool((vector > 0).all()) and float(vector.max()) == 1.0 and float(vector[3]) == float(vector.min())
    assert float(vector[3]) < float(vector[:3].min())                          # the all-zero channel is below all
    assert torch.argsort(vector[:3]).tolist() == torch.argsort(raw[:3]).tolist()   # the order of the removals
    assert model.training and not model.relu.training                          # flags put back, no hook left, no write
    assert all(len(module._forward_pre_hooks) == 0 for module in model.modules())
    assert _same_state(model, _copy_rig(scale))
    pruning.bind_scores_by_name(model, "redundancy", scores)
    group, _row = _conv1_group_row(model)
    importance = pruning.group_importance(group, "redundancy")
    assert float(importance[3]) == 0.0 and bool((importance[:3] > 0).all())    # only the all-zero filter counts as gone
    assert torch.allclose(importance[:3].double(), vector[:3], atol=1e-6)      # the group's vector, as the weights' dtype
    if scale == 2.0:
        kept = pruning.select_group_survivors(group, 0.5, mode="redundancy").tolist()
        assert kept == sorted([c for c in (0, 1) if float(raw[c]) == 2.0] + [2])
    assert not pruning._MEASURED_STATE["bound"] and pruning._REDUND_STATE["bound"]    # its own table and flag


def test_a_group_with_no_full_width_conv2d_reader_is_unmeasured_and_ranks_by_l1():
    model = _copy_rig(2.0)
    report = {}
    scores = pruning.redundancy_scores_by_name(model, _noise(2), report=report)   # conv2's group: only the Linear reads it
    assert set(scores) == {"conv1"} and report["groups"] == 1
    assert report["unmeasured"] == [("conv2", "no full-width Conv2d reader")]
    gap = GapNet().eval()                                                      # the same for a Linear-only network
    lines = []
    got = pruning.data_scores(gap, "redundancy", _gap_batches(1), log=lines.append, source="a test")
    assert got == {} and len(lines) == 1
    assert lines[0].startswith("[eval] cut scores redundancy: 0 channels of 0 groups on 1 train batches in ")
    assert "(a test)" in lines[0] and "WARNING 1 not measured, ranked by L1 (conv: no full-width Conv2d reader)" in lines[0]
    pruning.bind_scores_by_name(gap, "redundancy", got)
    assert torch.equal(pruning.filter_importance(gap.conv, "redundancy"), pruning.filter_importance(gap.conv, "l1"))
    group = _plan(gap)[0][0]
    assert torch.equal(pruning.group_importance(group, "redundancy"), pruning.group_importance(group, "l1"))


def test_data_scores_logs_the_redundancy_line():
    model = _random(TinyRes)
    lines = []
    scores = pruning.data_scores(model, "redundancy", _batches(2), log=lines.append, source="the rig")
    assert set(scores) == {"stem", "conv1", "conv2"} and scores["stem"] is scores["conv2"]   # one vector per group
    assert len(lines) == 1 and lines[0].startswith("[eval] cut scores redundancy: 11 channels of 2 groups on 2 train batches in ")
    assert lines[0].endswith("(the rig)") and "WARNING" not in lines[0]
    with pytest.raises(ValueError):
        pruning.data_scores(model, "l2", _batches(1))
    with pytest.raises(ValueError, match="at least one calibration batch"):
        pruning.redundancy_scores_by_name(model, [])


# ------------------------------------------------------------------ refusals


def test_redundancy_without_bound_scores_never_ranks_by_l1():
    layer = nn.Conv2d(3, 4, 3)
    with pytest.raises(ValueError, match="no scores bound"):
        pruning.filter_importance(layer, "redundancy")
    with pytest.raises(ValueError, match="no scores bound"):
        pruning.select_surviving_filters(layer, 0.5, mode="redundancy")
    holder = nn.Sequential(layer)
    pruning.bind_scores_by_name(holder, "measured", {})                        # another criterion's scores do not count
    with pytest.raises(ValueError, match="no scores bound"):
        pruning.filter_importance(layer, "redundancy")
    pruning.bind_scores_by_name(holder, "redundancy", {})                      # bound, but this layer holds none: L1
    assert torch.equal(pruning.filter_importance(layer, "redundancy"), pruning.filter_importance(layer, "l1"))
    pruning.unbind_scores()
    with pytest.raises(ValueError, match="no scores bound"):
        pruning.filter_importance(layer, "redundancy")
    assert torch.equal(pruning.filter_importance(layer, "taylor"), pruning.filter_importance(layer, "l1"))   # as before


def test_cut_to_without_bound_batches_is_refused(monkeypatch):
    model = _copy_rig(2.0)
    group, row = _conv1_group_row(model)
    plan = _plan(model)
    monkeypatch.setenv(FLAG, "redundancy")
    with pytest.raises(ValueError, match="bind_cut_calibration"):
        alloc_walk.cut_to(model, plan, {row: 0.5}, RIG_SHAPE)
    with pytest.raises(ValueError, match="bind_cut_calibration"):
        alloc_walk.cut_scores(model, plan, "redundancy")
    with pytest.raises(ValueError, match="bind_cut_calibration"):
        alloc_walk._group_magnitudes(group)
    assert _same_state(alloc_walk.cut_to(model, plan, {}, RIG_SHAPE), model)   # a call that cuts nothing ranks nothing
    alloc_walk.bind_cut_calibration(_noise(2))
    monkeypatch.setenv(REDUND, "3")                                            # more batches than are bound
    with pytest.raises(ValueError, match=f"{REDUND}=3"):
        alloc_walk.cut_to(model, plan, {row: 0.5}, RIG_SHAPE)
    monkeypatch.setenv(REDUND, "2")
    assert alloc_walk.cut_to(model, plan, {row: 0.5}, RIG_SHAPE).conv1.out_channels == 2
    alloc_walk.bind_cut_calibration(None)
    with pytest.raises(ValueError, match="bind_cut_calibration"):
        alloc_walk.cut_to(model, plan, {row: 0.5}, RIG_SHAPE)


# ------------------------------------------------------------------ cut_to


def test_unset_cuts_exactly_as_before_and_reads_none_of_this(monkeypatch):
    model = _random(TinyRes)
    plan = _plan(model)
    keeps = {row: 0.6 for _group, row in plan}
    monkeypatch.setattr(alloc_walk, "cut_scores", lambda *a, **k: pytest.fail("the flag names no data criterion"))
    monkeypatch.setattr(pruning, "data_scores", lambda *a, **k: pytest.fail("the flag names no data criterion"))
    monkeypatch.setattr(pruning, "redundancy_scores_by_name", lambda *a, **k: pytest.fail("the flag is unset"))
    old = _old_cut_to(model, plan, keeps, SHAPE)
    assert _same_state(alloc_walk.cut_to(model, plan, keeps, SHAPE), old)
    alloc_walk.bind_cut_calibration(_batches(4))                               # bound batches alone change nothing
    assert _same_state(alloc_walk.cut_to(model, plan, keeps, SHAPE), old)
    monkeypatch.setenv(FLAG, "l1")
    assert _same_state(alloc_walk.cut_to(model, plan, keeps, SHAPE), old)
    assert not pruning._REDUND_SCORES and not pruning._REDUND_STATE["bound"]


@pytest.mark.parametrize("build", [TinyRes, TinyMobile])
def test_cut_to_lands_the_widths_l1_lands(monkeypatch, build):
    model = _random(build)
    plan = _plan(model)
    rows = [row for _group, row in plan]
    keeps = {row: 0.6 for row in rows}
    l1 = alloc_walk.cut_to(model, plan, keeps, SHAPE)
    l1_widths = alloc_walk.group_widths(l1, rows)
    before = copy.deepcopy(model.state_dict())
    alloc_walk.bind_cut_calibration(_batches(4))
    monkeypatch.setenv(FLAG, "redundancy")
    cut = alloc_walk.cut_to(model, plan, keeps, SHAPE)
    assert alloc_walk.group_widths(cut, rows) == l1_widths                     # only the survivors can differ
    assert all(l1_widths[row] < int(group.width) for group, row in plan)       # and every group was cut
    assert utils.calc_num_parameters(cut) == utils.calc_num_parameters(l1)
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)               # the origin: weights and BN statistics
    assert all(len(module._forward_pre_hooks) == 0 for module in model.modules())
    assert not model.training and all(p.grad is None for p in model.parameters())
    assert not pruning.scores_bound("redundancy") and not pruning._REDUND_SCORES and not pruning._REDUND_STATE["bound"]


def test_a_cut_keeps_a_channel_l1_drops_when_the_other_two_are_copies(monkeypatch):
    model = _copy_rig(0.5)                                                     # channel 2 is small: L1 drops it
    group, row = _conv1_group_row(model)
    plan = _plan(model)
    l1 = alloc_walk.cut_to(model, plan, {row: 0.5}, RIG_SHAPE)
    w1 = l1.conv1.weight.detach().reshape(2, 2)
    assert sorted(w1[:, 0].tolist()) == [1.0, 1.0] and w1[:, 1].abs().sum() == 0      # both copies survive
    alloc_walk.bind_cut_calibration(_noise(3))
    monkeypatch.setenv(FLAG, "redundancy")
    cut = alloc_walk.cut_to(model, plan, {row: 0.5}, RIG_SHAPE)
    w2 = cut.conv1.weight.detach().reshape(2, 2)
    assert cut.conv1.out_channels == cut.conv2.in_channels == 2                # the width L1 leaves
    assert sorted(w2[:, 0].tolist()) == [0.0, 1.0] and sorted(w2[:, 1].tolist()) == [0.0, 0.5]   # one copy, and channel 2


# ------------------------------------------------------------------ once per origin, by name


def test_a_loop_of_cuts_scores_the_origin_once(monkeypatch):
    model = _random(TinyRes)
    plan = _plan(model)
    rows = [row for _group, row in plan]
    calls, lines = [], []
    real = pruning.data_scores
    monkeypatch.setattr(pruning, "data_scores", lambda *a, **k: (calls.append(a[1]), real(*a, **k))[1])
    monkeypatch.setattr(utils, "print_flush", lambda *a, **k: lines.append(" ".join(str(x) for x in a)))
    alloc_walk.bind_cut_calibration(_batches(4))
    monkeypatch.setenv(FLAG, "redundancy")
    cuts = [alloc_walk.cut_to(model, plan, {row: keep for row in rows}, SHAPE) for keep in (0.8, 0.6, 0.4, 0.6)]
    assert calls == ["redundancy"]                                             # one computation for the four cuts
    scored = [line for line in lines if line.startswith("[eval] cut scores redundancy: ")]
    assert len(scored) == 1 and "one-shot cuts of TinyRes" in scored[0] and "on 2 train batches" in scored[0]
    assert scored[0].startswith("[eval] cut scores redundancy: 11 channels of 2 groups ")
    assert _same_state(cuts[1], cuts[3])                                       # the same keeps: the same network


def test_the_scores_are_kept_by_content_a_copy_reads_them_and_changed_weights_do_not(monkeypatch):
    model = _random(TinyRes)
    plan = _plan(model)
    calls = []
    real = pruning.data_scores
    monkeypatch.setattr(pruning, "data_scores", lambda *a, **k: (calls.append(a[1]), real(*a, **k))[1])
    alloc_walk.bind_cut_calibration(_batches(4))
    first = alloc_walk.cut_scores(model, plan, "redundancy")
    assert alloc_walk.cut_scores(model, plan, "redundancy") is first and len(calls) == 1
    assert set(first) == {"stem", "conv1", "conv2"}
    twin = copy.deepcopy(model)                                                # another object, the same network: a hit
    assert alloc_walk.cut_scores(twin, _plan(twin), "redundancy") is first and len(calls) == 1
    with torch.no_grad():
        twin.conv1.weight[0, 0, 0, 0] += 0.5                                   # one weight moves: not that network
    changed = alloc_walk.cut_scores(twin, _plan(twin), "redundancy")
    assert changed is not first and len(calls) == 2
    assert alloc_walk.cut_scores(twin, _plan(twin), "redundancy") is changed and len(calls) == 2
    back = alloc_walk.cut_scores(model, plan, "redundancy")                    # one origin is kept at a time
    assert len(calls) == 3 and all(torch.allclose(back[name], first[name], atol=1e-9) for name in first)
    monkeypatch.setenv(REDUND, "1")                                            # its own count is part of the key
    assert alloc_walk.cut_scores(model, plan, "redundancy") is not back and len(calls) == 4
    alloc_walk.bind_cut_calibration(_batches(4, seed=7))                       # other batches: scored again
    assert alloc_walk.cut_scores(model, plan, "redundancy") is not back and len(calls) == 5


def test_a_later_plan_adds_the_groups_it_names(monkeypatch):
    model = _random(TinyRes)
    plan = _plan(model)
    calls = []
    real = pruning.data_scores
    monkeypatch.setattr(pruning, "data_scores", lambda *a, **k: (calls.append(len(k["layers"])), real(*a, **k))[1])
    alloc_walk.bind_cut_calibration(_batches(2))
    first = alloc_walk.cut_scores(model, plan[1:], "redundancy")
    assert set(first) == {"conv1"} and calls == [1]
    second = alloc_walk.cut_scores(model, plan, "redundancy")
    assert second is first and set(second) == {"conv1", "stem", "conv2"} and calls == [1, 1]
    assert alloc_walk.cut_scores(model, plan, "redundancy") is first and calls == [1, 1]


def test_the_magnitude_kinds_read_the_redundancy_scores(monkeypatch):
    model = _random(TinyRes)
    plan = _plan(model)
    alloc_walk.bind_cut_calibration(_batches(4))
    monkeypatch.setenv(FLAG, "redundancy")
    pruning.bind_scores_by_name(model, "redundancy", alloc_walk.cut_scores(model, plan, "redundancy"))
    for group, _row in plan:
        got = alloc_walk._group_magnitudes(group)
        assert got == pruning.group_importance(group, "redundancy").tolist() and min(got) > 0.0
    pruning.unbind_scores()
    widths, info = alloc_walk.plan_targets(model, None, SHAPE, "global_mag", 0.6)
    assert not pruning.scores_bound("redundancy") and not pruning._REDUND_SCORES
    assert info["kind"] == "global_mag" and set(widths) == {row for _group, row in plan}


# ------------------------------------------------------------------ the walk's cut


def test_the_walks_cut_scores_the_model_it_cuts_on_train_batches(monkeypatch):
    monkeypatch.setenv("SPECTRA_FIXED_TARGET", "1")
    monkeypatch.setenv(FLAG, "redundancy")
    monkeypatch.setenv(REDUND, "2")                                            # the tiny train loader holds two batches
    lines = []
    monkeypatch.setattr(utils, "print_flush", lambda *a, **k: lines.append(" ".join(str(x) for x in a)))
    model = _walk_rig()
    row = _conv1_row(model)
    batches = group_sensitivity.calibration_batches(_tiny_loader(), 2, "cpu")  # the loader's first two train batches
    twin = copy.deepcopy(model)
    vector = pruning.data_scores(twin, "redundancy", batches, layers=[twin.block.conv1])["block.conv1"].to(torch.float32)
    want = sorted(torch.topk(vector, 8).indices.tolist())
    env, _ = _target_env(model, target=0.05, accs=[0.9] * 5)
    env.row_idx = row + 1
    env.step(0.5, ranking="l1")                                                # the flag wins over the action's ranking
    assert _walk_survivors(env.current_model) == want
    assert env.current_model.block.conv1.out_channels == 8                     # the width an L1 cut leaves
    scored = [line for line in lines if line.startswith("[eval] cut scores redundancy: ")]
    assert len(scored) == 1 and f"(walk step 0, row {row})" in scored[0] and "on 2 train batches in " in scored[0]
    assert [line for line in lines if line.startswith("[eval] cut importance: ")] == [
        f"[eval] cut importance: redundancy (SPECTRA_CUT_IMPORTANCE), 2 calibration train batches ({REDUND})"]
    assert not pruning.scores_bound("redundancy") and not pruning._REDUND_SCORES


def test_the_walk_refuses_redundancy_it_cannot_score():
    model = _walk_rig()
    env, _ = _target_env(model, target=0.05, accs=[0.9])
    env.train_loader = None
    with pytest.raises(ValueError, match="no train loader"):
        env._bind_cut_scores("redundancy", model.block.conv1, 0)
    assert not pruning.scores_bound("redundancy")
