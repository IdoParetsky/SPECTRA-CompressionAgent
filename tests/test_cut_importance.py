"""
``SPECTRA_CUT_IMPORTANCE`` (queue row FILT; default off), CPU only, small toy networks.

The flag names the channel ranking every cut made while an evaluation cuts a network takes in place of L1:
``alloc_walk.cut_to`` (the plan's one-shot cuts), ``alloc_walk._group_magnitudes`` (the magnitude kinds' scores) and
``NetworkEnv.step`` (the walk's cut). Unset, every call is exactly as before; the training path
(``plan_agent.MaskedCut``) never reads it.

    python -m pytest tests/test_cut_importance.py -v
"""

import copy
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.test_pruning import ResidualNet, _init_static_conf  # noqa: E402

_init_static_conf()

from tests.test_plan_agent import SHAPE, ZOO, _randomize_norms  # noqa: E402
from tests.test_v10_fixed_target import _target_env  # noqa: E402
from NetworkFeatureExtraction.src.ModelWithRows import ModelWithRows  # noqa: E402
from src import alloc_walk, fortify, plan_agent  # noqa: E402
import src.group_sensitivity as group_sensitivity  # noqa: E402
import src.pruning as pruning  # noqa: E402
import src.run_recorder as recorder  # noqa: E402
import src.utils as utils  # noqa: E402

FLAG = "SPECTRA_CUT_IMPORTANCE"
LINE = "[eval] cut importance: {} (SPECTRA_CUT_IMPORTANCE)"
FLAG_PREFIXES = ("SPECTRA_CUT_", "SPECTRA_FILTER_IMPORTANCE", "SPECTRA_SEED", "SPECTRA_FIXED_TARGET", "SPECTRA_ALLOC_",
                 "SPECTRA_PLAN_", "SPECTRA_GROUP_ONCE", "SPECTRA_ACTION_MENU", "SPECTRA_WIDTH_LADDER")
LOW, HIGH = list(range(8)), list(range(8, 16))        # the two halves of the 16-wide group the toy rigs split


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith(FLAG_PREFIXES):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(recorder, "record", lambda *a, **k: None)
    monkeypatch.setattr(fortify, "_CUT_IMPORTANCE_ANNOUNCED", None)
    pruning._RANDOM_RANK.update(gen=None, seed=None)
    yield
    pruning._RANDOM_RANK.update(gen=None, seed=None)       # the random ranking's generator is process-wide


# ------------------------------------------------------------------ toy networks that make the criteria disagree


def _rigged(mode):
    """ResidualNet whose free 16-wide group (``block.conv1`` + ``bn1``, fed by ``stem``'s group, read by ``conv2``) is
    built so that a cut to 8 channels keeps ``LOW`` under L1 and ``HIGH`` under ``mode`` (``LOW`` under ``bn_scale``
    the other way round). ``block.bn1.bias`` carries 1..16, a tag no criterion reads, to name the survivors.
    ``l2`` (and ``random``): filters 0-7 are dense 1+0.01i (L1 144+, L2 12+), filters 8-15 one spike 20+j (L1 20+, L2
    20+). ``fpgm``: filters 0-7 are all ones, filters 8-15 ones with one entry 0.5 each (L1 143.5; each is 0.5 from the
    ones and 0.707 from the others, so its distance sum 8.95 beats the ones' 4). ``bn_scale``: filter i is all 1+i (L1
    rises with i) and ``bn1.weight`` is 16-i (falls with i)."""
    torch.manual_seed(0)
    model = ResidualNet().eval()
    conv1, bn1 = model.block.conv1, model.block.bn1
    w = torch.zeros(16, 16 * 9)
    gamma = torch.ones(16)
    if mode in ("l2", "random"):
        for i in LOW:
            w[i] = 1.0 + 0.01 * i
        for j in range(8):
            w[8 + j, 0] = 20.0 + j
    elif mode == "fpgm":
        w[:] = 1.0
        for k in range(8):
            w[8 + k, k] = 0.5
    elif mode == "bn_scale":
        for i in range(16):
            w[i] = 1.0 + i
        gamma = 16.0 - torch.arange(16).float()
    else:
        raise AssertionError(mode)
    with torch.no_grad():
        conv1.weight.copy_(w.view(16, 16, 3, 3))
        bn1.weight.copy_(gamma)
        bn1.bias.copy_(torch.arange(1, 17).float())
    return model


def _conv1_plan(model):
    """``(plan, row, group)`` of the group ``block.conv1`` produces."""
    plan = group_sensitivity.group_plan(ModelWithRows(model))
    for group, row in plan:
        if any(p is model.block.conv1 for p in group.producers):
            return plan, row, group
    raise AssertionError("no group produced by block.conv1")


def _survivors(cut):
    """Origin indices of the channels of ``block.conv1`` that ``cut`` kept."""
    return (cut.block.bn1.bias.detach().round().long() - 1).tolist()


def _cut_conv1(model, rate=0.5):
    plan, row, _group = _conv1_plan(model)
    cut = alloc_walk.cut_to(model, plan, {row: rate}, SHAPE)
    assert alloc_walk.group_widths(cut, [row])[row] == pruning.target_width(16, rate)   # the plan's width
    return cut, row


L1_KEEPS = {"l2": LOW, "fpgm": LOW, "bn_scale": HIGH}
MODE_KEEPS = {"l2": HIGH, "fpgm": HIGH, "bn_scale": LOW}


# ------------------------------------------------------------------ the reader


def test_unset_empty_and_blank_read_as_off(monkeypatch):
    assert fortify.cut_importance() is None
    for raw in ("", "   "):
        monkeypatch.setenv(FLAG, raw)
        assert fortify.cut_importance() is None


def test_the_reader_normalises_the_mode_and_an_unknown_one_raises(monkeypatch):
    for raw, want in ((" L2 ", "l2"), ("fpgm", "fpgm"), ("bn_scale", "bn_scale"), ("bn", "bn_scale"),
                      ("Random", "random"), ("l1", "l1")):
        monkeypatch.setenv(FLAG, raw)
        assert fortify.cut_importance() == want
    for raw in ("shuffled", "l3"):                    # unknown names (taylor and measured are data criteria since FSEL)
        monkeypatch.setenv(FLAG, raw)
        with pytest.raises(ValueError):
            fortify.cut_importance()
    model = _rigged("l2")
    plan, row, _group = _conv1_plan(model)
    with pytest.raises(ValueError):
        alloc_walk.cut_to(model, plan, {row: 0.5}, SHAPE)


def test_the_flag_logs_once_and_unset_logs_nothing(monkeypatch):
    lines = []
    assert fortify.announce_cut_importance(lines.append) is None and lines == []
    monkeypatch.setenv(FLAG, "l2")
    assert fortify.announce_cut_importance(lines.append) == "l2"
    assert fortify.announce_cut_importance(lines.append) == "l2"
    assert lines == [LINE.format("l2")]


# ------------------------------------------------------------------ cut_to


def _thin():
    torch.manual_seed(0)
    model = ZOO["thin_r20_w4"]().eval()
    _randomize_norms(model)
    return model


def _old_cut_to(model, plan, keeps, input_shape):
    """``alloc_walk.cut_to`` as it was before the flag: every cut an explicit L1."""
    from src.NetworkEnv import prune_current_model
    mwr = ModelWithRows(copy.deepcopy(model))
    for _group, row in plan:
        rate = float(keeps.get(row, 1.0))
        if rate >= 1.0 - 1e-9:
            continue
        mwr = prune_current_model(mwr, rate, row, quiet=True, record=False, input_shape=input_shape, importance="l1")
        mwr = ModelWithRows(mwr.model)
    return mwr.model


def _same_state(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)


def _tagged_thin():
    """The thin ResNet-20 with every BatchNorm bias tagged 1..C, so survivors can be read off after any cut."""
    model = _thin()
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.bias.data = torch.arange(1, module.num_features + 1).float()
    return model


def _survivors_by_norm(model):
    return {name: tuple((m.bias.detach().round().long() - 1).tolist())
            for name, m in model.named_modules() if isinstance(m, torch.nn.BatchNorm2d)}


def test_unset_and_explicit_l1_cut_identically_and_as_before(monkeypatch):
    model = _tagged_thin()
    plan = group_sensitivity.group_plan(ModelWithRows(model))
    keeps = {row: 0.7 for _group, row in plan}
    unset = alloc_walk.cut_to(model, plan, keeps, SHAPE)
    monkeypatch.setenv(FLAG, "l1")
    explicit = alloc_walk.cut_to(model, plan, keeps, SHAPE)
    assert _same_state(unset, explicit) and _survivors_by_norm(unset) == _survivors_by_norm(explicit)
    assert _same_state(unset, _old_cut_to(model, plan, keeps, SHAPE))          # and as the code was before the flag
    assert any(len(v) < len(t) for v, t in zip(_survivors_by_norm(unset).values(), _survivors_by_norm(model).values()))


@pytest.mark.parametrize("mode", ["l2", "fpgm", "bn_scale", "random"])
def test_every_mode_cuts_the_plans_widths_on_a_coupled_net(monkeypatch, mode):
    model = _thin()
    plan = group_sensitivity.group_plan(ModelWithRows(model))
    rows = [row for _group, row in plan]
    keeps = {row: 0.7 for row in rows}
    l1_widths = alloc_walk.group_widths(alloc_walk.cut_to(model, plan, keeps, SHAPE), rows)
    monkeypatch.setenv(FLAG, mode)
    cut = alloc_walk.cut_to(model, plan, keeps, SHAPE)
    assert alloc_walk.group_widths(cut, rows) == l1_widths
    assert any(l1_widths[row] < group.width for group, row in plan)             # the plan did cut
    assert utils.calc_num_parameters(cut) == utils.calc_num_parameters(_old_cut_to(model, plan, keeps, SHAPE))


@pytest.mark.parametrize("mode", ["l2", "fpgm", "bn_scale"])
def test_a_criterion_that_disagrees_with_l1_keeps_other_channels(monkeypatch, mode):
    model = _rigged(mode)
    cut, _row = _cut_conv1(model)
    assert _survivors(cut) == L1_KEEPS[mode]                                    # unset: L1, as designed
    monkeypatch.setenv(FLAG, "l1")
    assert _survivors(_cut_conv1(model)[0]) == L1_KEEPS[mode]                   # explicit l1 = unset
    monkeypatch.setenv(FLAG, mode)
    cut, _row = _cut_conv1(model)
    assert _survivors(cut) == MODE_KEEPS[mode] != L1_KEEPS[mode]
    assert cut.block.bn1.num_features == 8 and cut.block.conv1.out_channels == 8 and cut.block.conv2.in_channels == 8


def test_random_cuts_keep_the_plans_width_other_channels_and_the_seed(monkeypatch):
    model = _rigged("l2")
    assert _survivors(_cut_conv1(model)[0]) == LOW                              # L1
    monkeypatch.setenv(FLAG, "random")
    runs = []
    for seed in (5, 5):
        pruning.reset_random_rank(seed)
        runs.append(_survivors(_cut_conv1(model)[0]))
    assert all(len(set(r)) == 8 and r == sorted(r) for r in runs)
    assert runs[0] != LOW                                                       # not the L1 channels
    assert runs[0] == runs[1]                                                   # same seed, same cut
    monkeypatch.setenv("SPECTRA_CUT_RANK_SEED", "5")                            # the generator reads the env seed
    assert pruning.reset_random_rank() == 5 and _survivors(_cut_conv1(model)[0]) == runs[0]


def test_bn_scale_binds_the_planned_model_before_the_magnitude_scores(monkeypatch):
    monkeypatch.setenv(FLAG, "bn_scale")
    model = _thin()
    bound = []
    real = pruning.bind_bn_scales
    monkeypatch.setattr(pruning, "bind_bn_scales", lambda m: (bound.append(m), real(m))[1])
    alloc_walk.plan_targets(model, None, SHAPE, "global_mag", 0.5)
    assert bound and bound[0] is model                                          # the plan's own bind, before any cut


def test_the_magnitude_kinds_score_with_the_flags_ranking(monkeypatch):
    model = _rigged("l2")
    _plan, _row, group = _conv1_plan(model)
    l1 = pruning.group_importance(group, "l1").tolist()
    assert alloc_walk._group_magnitudes(group) == l1
    monkeypatch.setenv(FLAG, "l1")
    assert alloc_walk._group_magnitudes(group) == l1
    monkeypatch.setenv(FLAG, "l2")
    l2 = pruning.group_importance(group, "l2").tolist()
    assert alloc_walk._group_magnitudes(group) == l2 and l2 != l1


# ------------------------------------------------------------------ NetworkEnv.step (the walk's cut)


def _step(monkeypatch, flag, ranking, lines=None):
    """One ``env.step(0.5, ranking=...)`` on the l2 rig, at the row of ``block.conv1``; returns the survivors."""
    monkeypatch.setenv("SPECTRA_FIXED_TARGET", "1")
    if flag:
        monkeypatch.setenv(FLAG, flag)
    else:
        monkeypatch.delenv(FLAG, raising=False)
    if lines is not None:
        monkeypatch.setattr(utils, "print_flush", lambda *a, **k: lines.append(" ".join(str(x) for x in a)))
    model = _rigged("l2")
    _plan, row, _group = _conv1_plan(model)
    env, _ = _target_env(model, target=0.05, accs=[0.9] * 5)
    env.row_idx = row + 1
    env.step(0.5, ranking=ranking)
    return _survivors(env.current_model)


def test_the_walks_cut_takes_the_flags_ranking_over_the_actions(monkeypatch):
    assert _step(monkeypatch, "", None) == LOW                                  # unset: the environment default, L1
    assert _step(monkeypatch, "", "l1") == LOW
    assert _step(monkeypatch, "", "l2") == HIGH                                 # the action's own ranking, unchanged
    assert _step(monkeypatch, "l2", None) == HIGH                               # the flag, with no action ranking
    assert _step(monkeypatch, "l2", "l1") == HIGH                               # the flag over the action's l1
    assert _step(monkeypatch, "l1", "l2") == LOW                                # l1 named is L1, over the action's l2


def test_the_walks_cut_logs_the_flag_once_and_nothing_when_unset(monkeypatch):
    lines = []
    _step(monkeypatch, "", None, lines)
    assert not [ln for ln in lines if ln.startswith("[eval] cut importance")]
    lines = []
    _step(monkeypatch, "l2", None, lines)
    assert [ln for ln in lines if ln.startswith("[eval] cut importance")] == [LINE.format("l2")]


# ------------------------------------------------------------------ the training path is untouched


def test_the_trainers_masked_cut_ignores_the_flag(monkeypatch):
    model = _rigged("l2")
    _plan, row, _group = _conv1_plan(model)
    cutter = plan_agent.MaskedCut(model)
    off = {k: v.clone() for k, v in cutter.cut({row: 0.5}).state_dict().items()}
    assert float(off["block.conv1.weight"][8:].abs().sum()) == 0.0              # L1 kept 0-7, zeroed 8-15
    assert float(off["block.conv1.weight"][:8].abs().sum()) > 0.0
    for mode in ("l1", "l2", "fpgm", "bn_scale", "random"):
        monkeypatch.setenv(FLAG, mode)
        on = cutter.cut({row: 0.5}).state_dict()
        assert list(on) == list(off) and all(torch.equal(on[k], off[k]) for k in off), mode
