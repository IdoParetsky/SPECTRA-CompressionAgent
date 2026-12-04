"""
``SPECTRA_CUT_IMPORTANCE=taylor | measured`` (default off): the two data-driven channel rankings of an evaluation's
cuts. CPU only, on tiny networks built here.

``taylor`` is the first-order Taylor score of a filter's weights on calibration train batches. ``measured`` is the rise
of the calibration loss when one channel alone is removed from its coupled group, zeroed where every layer that reads
the group takes it in. ``alloc_walk.cut_to`` scores the network it copies once, keeps the scores by module name
(``alloc_walk.cut_scores``) and needs the batches bound (``alloc_walk.bind_cut_calibration``); ``NetworkEnv.step`` scores
the model it is about to cut on its own train loader. Unset, every call is exactly as before.

    python -m pytest tests/test_cut_importance_data.py -v
"""

import copy
import os
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.test_pruning import ResidualNet, _init_static_conf  # noqa: E402

_init_static_conf()

from tests.test_v10_fixed_target import _target_env, _tiny_loader  # noqa: E402
from NetworkFeatureExtraction.src.ModelWithRows import ModelWithRows  # noqa: E402
from src import alloc_walk, fortify  # noqa: E402
import src.NetworkEnv as network_env  # noqa: E402
import src.channel_groups as channel_groups  # noqa: E402
import src.group_sensitivity as group_sensitivity  # noqa: E402
import src.pruning as pruning  # noqa: E402
import src.run_recorder as recorder  # noqa: E402
import src.utils as utils  # noqa: E402

FLAG = "SPECTRA_CUT_IMPORTANCE"
CALIB = "SPECTRA_CUT_CALIB_BATCHES"
MEASURED = "SPECTRA_CUT_MEASURED_BATCHES"
FLAG_PREFIXES = ("SPECTRA_CUT_", "SPECTRA_FILTER_IMPORTANCE", "SPECTRA_SEED", "SPECTRA_FIXED_TARGET", "SPECTRA_ALLOC_",
                 "SPECTRA_PLAN_", "SPECTRA_GROUP_ONCE", "SPECTRA_ACTION_MENU", "SPECTRA_WIDTH_LADDER")
SHAPE = (3, 8, 8)                                     # the input of the random tiny networks
GAP_SHAPE = (1, 4, 4)                                 # the input of the rigs whose numbers are worked out by hand
GAP_WEIGHTS = [5.0, 5.1, 5.2, 1.0, -1.1, 0.0]         # one 1x1 filter per channel of the rigs' first convolution
DATA_MODES = ["taylor", "measured"]


def _reset():
    alloc_walk.bind_cut_calibration(None)
    pruning.unbind_scores()
    pruning._TAYLOR_SCORES.clear()
    pruning._MEASURED_SCORES.clear()
    pruning._MEASURED_STATE["bound"] = False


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


# ------------------------------------------------------------------ tiny networks


class GapNet(nn.Module):
    """conv 1x1 -> BatchNorm -> ReLU -> global average pool -> Linear: one planned group, read by the classifier."""

    def __init__(self, channels=6, classes=2):
        super().__init__()
        self.conv = nn.Conv2d(1, channels, 1)
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(channels, classes)

    def forward(self, x):
        return self.fc(self.flatten(self.pool(self.relu(self.bn(self.conv(x))))))


class TinyRes(nn.Module):
    """A stem convolution that no BatchNorm follows and one residual block. The stream is produced by ``stem`` and by
    ``conv2`` (through ``bn2``) and read by ``conv1`` and the classifier; ``conv1`` produces the block's inner group."""

    def __init__(self, in_channels=3, channels=6, inner=5, classes=3, kernel=3):
        super().__init__()
        self.stem = nn.Conv2d(in_channels, channels, kernel, padding=kernel // 2)
        self.conv1 = nn.Conv2d(channels, inner, kernel, padding=kernel // 2)
        self.bn1 = nn.BatchNorm2d(inner)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(inner, channels, kernel, padding=kernel // 2)
        self.bn2 = nn.BatchNorm2d(channels)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(channels, classes)

    def forward(self, x):
        x = self.stem(x)
        out = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(x + self.bn2(self.conv2(out)))
        return self.fc(self.flatten(self.pool(x)))


class TinyChain(nn.Module):
    """A VGG-like chain: one convolution with a BatchNorm, one without, and a classifier behind a flatten that reads
    four inputs per channel."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 5, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(5)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(5, 6, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.AdaptiveAvgPool2d(2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(24, 3)

    def forward(self, x):
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.conv2(x)))
        return self.fc(self.flatten(x))


class TinyMobile(nn.Module):
    """A stem and one MobileNetV2 block (expand 1x1, depthwise 3x3, project 1x1, ReLU6 in place, residual sum): the
    expanded group holds a depthwise convolution and two BatchNorms between its producer and its one reader."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 4, 3, padding=1, bias=False)
        self.bn0 = nn.BatchNorm2d(4)
        self.act0 = nn.ReLU6(inplace=True)
        self.expand = nn.Conv2d(4, 8, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(8)
        self.act1 = nn.ReLU6(inplace=True)
        self.depthwise = nn.Conv2d(8, 8, 3, padding=1, groups=8, bias=False)
        self.bn2 = nn.BatchNorm2d(8)
        self.act2 = nn.ReLU6(inplace=True)
        self.project = nn.Conv2d(8, 4, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(4, 3)

    def forward(self, x):
        x = self.act0(self.bn0(self.stem(x)))
        out = self.act1(self.bn1(self.expand(x)))
        out = self.act2(self.bn2(self.depthwise(out)))
        x = x + self.bn3(self.project(out))
        return self.fc(self.flatten(self.pool(x)))


def _random(build, seed=0):
    """``build()`` in eval mode with random weights and BatchNorms that are not the identity."""
    torch.manual_seed(seed)
    model = build().eval()
    gen = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                n = module.num_features
                module.weight.copy_(torch.rand(n, generator=gen) + 0.5)
                module.bias.copy_(torch.randn(n, generator=gen) * 0.1)
                module.running_mean.copy_(torch.randn(n, generator=gen) * 0.1)
                module.running_var.copy_(torch.rand(n, generator=gen) + 0.5)
    return model


def _batches(n=4, size=8, classes=3, seed=0):
    gen = torch.Generator().manual_seed(100 + seed)
    return [(torch.randn(size, *SHAPE, generator=gen), torch.randint(0, classes, (size,), generator=gen))
            for _ in range(n)]


def _plan(model):
    return group_sensitivity.group_plan(ModelWithRows(model))


def _names(model):
    return {id(module): name for name, module in model.named_modules()}


def _key(model, group):
    names = _names(model)
    return tuple(sorted(names[id(m)] for m in list(group.producers) + list(group.depthwise)))


def _same_state(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)


def _old_cut_to(model, plan, keeps, input_shape):
    """``alloc_walk.cut_to`` as it was before any flag: every cut an explicit L1."""
    mwr = ModelWithRows(copy.deepcopy(model))
    for _group, row in plan:
        rate = float(keeps.get(row, 1.0))
        if rate >= 1.0 - 1e-9:
            continue
        mwr = network_env.prune_current_model(mwr, rate, row, quiet=True, record=False, input_shape=input_shape,
                                              importance="l1")
        mwr = ModelWithRows(mwr.model)
    return mwr.model


def _loss_without(model, row, channel, batches):
    """The calibration loss of a copy of ``model`` whose group at ``row`` has really lost ``channel``: the structural
    edit itself, on every producer, BatchNorm and reader of the group."""
    mwr = ModelWithRows(copy.deepcopy(model))
    groups = channel_groups.build_channel_groups(mwr.model)
    group = channel_groups.group_of(groups, mwr.all_layers[mwr.row_to_main_layer[row]])
    keep = torch.tensor([c for c in range(int(group.width)) if c != channel], dtype=torch.long)
    assert pruning.prune_group_structurally(mwr, group, keep)
    return group_sensitivity.calib_loss(mwr.model, batches)


# The rigs: 1x1 convolutions on constant images, so every number can be worked out by hand. Images of class 1 are all
# +1 and images of class 0 all -1. Filter 3 (weight 1) fires on class 1 only and the classifier reads the class from
# it; filter 4 (weight -1.1) fires on class 0 only and helps a little; filters 0-2 are the largest and feed nothing
# (the classifier's weights on them are 0); filter 5 is all zeros. Without channel 3 every class-1 image is lost.
#   base loss 0.0821; loss rise without channel 3: 0.6323, without channel 4: 0.0989, without 0, 1 or 2: exactly 0.
#   Taylor |w * dL/dw| per batch: channel 3 0.0949, channel 4 0.0600, channels 0-2 exactly 0.
# An L1 cut keeps the largest filters (1 and 2 at a keep of 0.4); both data criteria keep 3 and 4.


def _gap_batches(n=4):
    x = torch.cat([torch.ones(4, *GAP_SHAPE), -torch.ones(4, *GAP_SHAPE)])
    y = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0])
    return [(x.clone(), y.clone()) for _ in range(n)]


def _rig_classifier(fc):
    with torch.no_grad():
        fc.weight.zero_()
        fc.weight[:, 3] = torch.tensor([-2.0, 2.0])
        fc.weight[:, 4] = torch.tensor([0.5, -0.5])
        fc.weight[:, 5] = torch.tensor([1.0, -1.0])           # reads a channel that is always 0
        fc.bias.copy_(torch.tensor([1.0, 0.0]))


def _gap_rig():
    model = GapNet().eval()
    with torch.no_grad():
        model.conv.weight.copy_(torch.tensor(GAP_WEIGHTS).view(6, 1, 1, 1))
        model.conv.bias.zero_()
    _rig_classifier(model.fc)
    return model


def _stream_rig():
    """``TinyRes`` whose residual stream carries the same signal as ``_gap_rig``, from ``stem`` alone: ``conv2`` is all
    zeros, so the block adds nothing, and no BatchNorm stands between ``stem`` and the stream's readers."""
    torch.manual_seed(0)
    model = TinyRes(in_channels=1, channels=6, inner=5, classes=2, kernel=1).eval()
    with torch.no_grad():
        model.stem.weight.copy_(torch.tensor(GAP_WEIGHTS).view(6, 1, 1, 1))
        model.stem.bias.zero_()
        model.conv2.weight.zero_()
        model.conv2.bias.zero_()
    _rig_classifier(model.fc)
    return model


def _survivors(layer):
    """Origin indices of the rig filters ``layer`` still holds."""
    return [GAP_WEIGHTS.index(round(float(v), 3)) for v in layer.weight.detach().flatten().tolist()]


# ------------------------------------------------------------------ the reader and its keys


def test_the_reader_accepts_the_two_data_criteria(monkeypatch):
    assert fortify.cut_importance() is None
    for raw, want in ((" Taylor ", "taylor"), ("molchanov", "taylor"), ("measured", "measured"),
                      ("MEASURED", "measured"), ("l2", "l2")):
        monkeypatch.setenv(FLAG, raw)
        assert fortify.cut_importance() == want
    for raw in ("measure", "ablation", "l3"):
        monkeypatch.setenv(FLAG, raw)
        with pytest.raises(ValueError):
            fortify.cut_importance()
    assert pruning.DATA_MODES == ("taylor", "measured", "redundancy") and "measured" in pruning.IMPORTANCE_MODES
    assert pruning.normalize_importance_mode("Measured") == "measured"
    assert pruning.normalize_importance_mode("bogus") == "l1"          # the lenient reader is unchanged
    monkeypatch.setenv("SPECTRA_CUT_RANK", "taylor")                   # the walk's own ranking flag: as it was
    assert fortify.cut_rank() == "taylor"
    monkeypatch.setenv("SPECTRA_CUT_RANK", "measured")                 # which binds no scores: still refused there
    with pytest.raises(ValueError, match="SPECTRA_CUT_IMPORTANCE=measured"):
        fortify.cut_rank()


def test_each_criterion_has_its_own_batch_count(monkeypatch):
    assert fortify.cut_calib_batches() == 4 and fortify.cut_measured_batches() == 2
    monkeypatch.setenv(CALIB, " 3 ")
    monkeypatch.setenv(MEASURED, "1")
    assert fortify.cut_calib_batches() == 3 and fortify.cut_measured_batches() == 1
    for key, read in ((CALIB, fortify.cut_calib_batches), (MEASURED, fortify.cut_measured_batches)):
        for bad in ("0", "-2", "two", "1.5"):
            monkeypatch.setenv(key, bad)
            with pytest.raises(ValueError, match=key):
                read()


def test_the_flag_is_announced_once_with_its_batch_count(monkeypatch):
    lines = []
    assert fortify.announce_cut_importance(lines.append) is None and lines == []
    monkeypatch.setenv(FLAG, "taylor")
    assert fortify.announce_cut_importance(lines.append) == "taylor"
    assert fortify.announce_cut_importance(lines.append) == "taylor"
    monkeypatch.setenv(FLAG, "measured")
    monkeypatch.setenv(MEASURED, "3")
    assert fortify.announce_cut_importance(lines.append) == "measured"
    monkeypatch.setenv(FLAG, "l2")
    assert fortify.announce_cut_importance(lines.append) == "l2"
    assert lines == [
        "[eval] cut importance: taylor (SPECTRA_CUT_IMPORTANCE), 4 calibration train batches "
        "(SPECTRA_CUT_CALIB_BATCHES)",
        "[eval] cut importance: measured (SPECTRA_CUT_IMPORTANCE), 3 calibration train batches "
        "(SPECTRA_CUT_MEASURED_BATCHES)",
        "[eval] cut importance: l2 (SPECTRA_CUT_IMPORTANCE)"]                  # a weight criterion's line is as it was


# ------------------------------------------------------------------ scores that never reach 0


def test_positive_scores_keep_the_order_and_stay_above_zero():
    raw = torch.tensor([0.5, 0.0, -0.2, 0.0, 2.0, -0.2])
    tie = torch.tensor([9.0, 1.0, 5.0, 3.0, 0.1, 7.0])
    out = pruning._positive_scores(raw, tie)
    assert out.dtype == torch.float64 and float(out.max()) == 1.0 and bool((out > 0).all())
    # above 0 by value; the rest below all of them: by value, then by the tie score
    assert torch.argsort(out, descending=True).tolist() == [4, 0, 3, 1, 5, 2]
    assert float(out[0]) == pytest.approx(0.25, abs=1e-6) and float(out[3]) < 2e-9
    assert bool((out.to(torch.float32) > 0).all())                             # still above 0 as the weights' dtype
    both = pruning._positive_scores(torch.zeros(2), torch.ones(2))
    assert float(both[0]) > float(both[1]) > 0.0                               # a full tie: the earlier channel first
    low = pruning._positive_scores(torch.tensor([-1.0, -3.0]))
    assert float(low[0]) == 1.0 and 0.0 < float(low[1]) < 1.0                  # nothing above 0: still ordered
    odd = pruning._positive_scores(torch.tensor([float("nan"), 1.0, 0.5]))
    assert int(torch.argmax(odd)) == 0 and bool(torch.isfinite(odd).all())     # not finite: the most important
    assert pruning._positive_scores(torch.zeros(0)).numel() == 0


def test_measured_without_bound_scores_never_ranks_by_l1():
    layer = nn.Conv2d(3, 4, 3)
    with pytest.raises(ValueError, match="no scores bound"):
        pruning.filter_importance(layer, "measured")
    with pytest.raises(ValueError, match="no scores bound"):
        pruning.select_surviving_filters(layer, 0.5, mode="measured")
    assert pruning.rebind_named_scores(layer) == 0                             # nothing in force by name: a no-op
    assert torch.equal(pruning.filter_importance(layer, "taylor"), pruning.filter_importance(layer, "l1"))  # as before


# ------------------------------------------------------------------ measured: the loss rise of one channel's removal


def test_measured_ranks_the_essential_channel_highest_and_the_all_zero_channel_lowest():
    model = _gap_rig()
    report = {}
    scores = pruning.measured_scores_by_name(model, _gap_batches(2), report=report)
    assert set(scores) == {"conv"} and report["unmeasured"] == []
    assert (report["groups"], report["channels"], report["batches"]) == (1, 5, 2)   # the all-zero channel: no forward
    assert report["base_loss"] == pytest.approx(0.0821, abs=2e-3)
    raw = report["raw"][("conv",)]
    assert int(torch.argmax(raw)) == 3 and float(raw[3]) == pytest.approx(0.6323, abs=2e-3)   # class 1 is lost
    assert float(raw[4]) == pytest.approx(0.0989, abs=2e-3)
    assert float(raw[:3].abs().max()) == 0.0 and float(raw[5]) == 0.0           # channels that feed nothing; the zero one
    vector = scores["conv"]
    assert torch.argsort(vector, descending=True).tolist() == [3, 4, 2, 1, 0, 5]   # ties at 0 fall back on L1
    assert bool((vector > 0).all()) and float(vector[3]) == 1.0
    pruning.bind_scores_by_name(model, "measured", scores)
    group = _plan(model)[0][0]
    importance = pruning.group_importance(group, "measured")
    assert torch.argsort(importance, descending=True).tolist() == [3, 4, 2, 1, 0, 5]
    assert float(importance[5]) == 0.0 and bool((importance[:5] > 0).all())     # only the all-zero filter counts as gone
    assert pruning.select_group_survivors(group, 0.4, mode="measured").tolist() == [3, 4]
    assert pruning.select_group_survivors(group, 0.4, mode="l1").tolist() == [1, 2]
    assert _same_state(model, _gap_rig()) and not model.training               # nothing written, eval mode kept


@pytest.mark.parametrize("build", [TinyRes, TinyChain, TinyMobile])
def test_the_measured_rise_is_the_loss_after_really_cutting_that_channel(build):
    model = _random(build)
    batches = _batches(2)
    plan = _plan(model)
    report = {}
    scores = pruning.measured_scores_by_name(model, batches, report=report)
    assert report["unmeasured"] == [] and report["groups"] == len(plan) == 2
    assert report["channels"] == sum(int(group.width) for group, _row in plan)
    base = group_sensitivity.calib_loss(model, batches)
    assert report["base_loss"] == pytest.approx(base, abs=1e-6)
    for group, row in plan:
        key = _key(model, group)
        raw = report["raw"][key]
        assert tuple(raw.shape) == (int(group.width),)
        for channel in range(int(group.width)):
            cut_loss = _loss_without(model, row, channel, batches)
            assert float(raw[channel]) == pytest.approx(cut_loss - base, abs=1e-4), (key, channel)
        assert all(scores[name] is scores[key[0]] for name in key)              # one vector for the whole group
        assert bool((scores[key[0]] > 0).all()) and float(scores[key[0]].max()) == 1.0
    assert all(len(module._forward_pre_hooks) == 0 for module in model.modules())   # every hook is gone


def test_a_residual_stream_is_masked_at_every_reader_so_no_producer_keeps_the_channel():
    model = _stream_rig()
    plan = _plan(model)
    (stream, stream_row), (inner, _inner_row) = plan
    assert _key(model, stream) == ("conv2", "stem") and _key(model, inner) == ("conv1",)   # two producers, one stream
    masks, reason = pruning._consumer_masks(stream, torch.device("cpu"))
    assert reason is None and {id(module) for module, _d, _s, _c in masks} == {id(model.conv1), id(model.fc)}
    for _module, _dim, size, cols in masks:
        assert size == 6 and sorted(cols) == list(range(6)) and all(cols[c].tolist() == [c] for c in cols)
    report = {}
    scores = pruning.measured_scores_by_name(model, _gap_batches(2), report=report)
    raw = report["raw"][("conv2", "stem")]
    # the stream's signal comes from the stem, which no BatchNorm follows: zeroing BatchNorm outputs alone would
    # leave it in place and read 0 here
    assert float(raw[3]) == pytest.approx(0.6323, abs=2e-3) and float(raw[4]) == pytest.approx(0.0989, abs=2e-3)
    assert float(raw[:3].abs().max()) == 0.0 and float(raw[5]) == 0.0
    assert float(report["raw"][("conv1",)].abs().max()) == 0.0                   # the block feeds the stream nothing
    assert scores["stem"] is scores["conv2"]
    base = group_sensitivity.calib_loss(model, _gap_batches(2))
    assert float(raw[3]) == pytest.approx(_loss_without(model, stream_row, 3, _gap_batches(2)) - base, abs=1e-4)
    pruning.bind_scores_by_name(model, "measured", scores)
    importance = pruning.group_importance(stream, "measured")                   # the group's vector, not a vote
    assert torch.argsort(importance, descending=True).tolist() == [3, 4, 2, 1, 0, 5] and float(importance[5]) == 0.0


def test_a_layer_whose_group_cannot_be_cut_is_reported_and_ranks_by_l1():
    model = _random(TinyRes)
    report, lines = {}, []
    assert pruning.measured_scores_by_name(model, _batches(1), layers=[model.fc], report=report) == {}
    assert len(report["unmeasured"]) == 1 and report["unmeasured"][0][0] == "fc"
    assert report["unmeasured"][0][1].startswith("its group is not prunable")
    scores = pruning.data_scores(model, "measured", _batches(1), layers=[model.fc, model.conv1], log=lines.append,
                                 source="a test")
    assert set(scores) == {"conv1"} and len(lines) == 1
    assert lines[0].startswith("[eval] cut scores measured: 5 channels of 1 groups on 1 train batches in ")
    assert "(a test)" in lines[0] and "WARNING 1 not measured, ranked by L1 (fc: its group is not prunable" in lines[0]
    pruning.bind_scores_by_name(model, "measured", scores)
    assert torch.equal(pruning.filter_importance(model.fc, "measured"), pruning.filter_importance(model.fc, "l1"))
    assert not torch.equal(pruning.filter_importance(model.conv1, "measured"),
                           pruning.filter_importance(model.conv1, "l1"))


# ------------------------------------------------------------------ taylor by module name


def _taylor_by_hand(model, batches):
    """``|sum over batches of w * dL/dw|`` per output filter of every Conv2d / Linear, on a copy."""
    twin = copy.deepcopy(model).eval()
    for param in twin.parameters():
        param.requires_grad_(True)
    sums = {}
    for x, y in batches:
        twin.zero_grad()
        nn.CrossEntropyLoss()(twin(x), y).backward()
        for name, module in twin.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                w = module.weight
                term = (w.detach() * w.grad.detach()).reshape(w.size(0), -1).sum(dim=1)
                sums[name] = sums.get(name, 0) + term
    return {name: value.abs().double() for name, value in sums.items()}


def test_taylor_scores_by_name_are_the_first_order_scores_and_leave_the_model_as_it_was():
    model = _random(TinyRes)
    model.train()
    model.bn1.eval()                                   # a mixed train / eval state, to be put back module by module
    model.conv1.bias.requires_grad_(False)
    model.fc.weight.requires_grad_(False)              # a frozen ranked weight: scored, then frozen again
    before = copy.deepcopy(model.state_dict())
    batches = _batches(3)
    with torch.no_grad():                              # a caller's no-grad context does not stop the backward pass
        scores = pruning.taylor_scores_by_name(model, batches)
    hand = _taylor_by_hand(model, batches)
    assert set(scores) == set(hand) == {"stem", "conv1", "conv2", "fc"}
    for name, raw in hand.items():
        assert torch.allclose(scores[name], raw / raw.max(), atol=1e-6), name
        assert bool((scores[name] > 0).all())
    assert model.training and not model.bn1.training and model.conv2.training
    assert not model.conv1.bias.requires_grad and not model.fc.weight.requires_grad and model.stem.weight.requires_grad
    assert all(p.grad is None for p in model.parameters()) and not pruning._TAYLOR_SCORES
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)               # BatchNorm statistics included


@pytest.mark.parametrize("mode", DATA_MODES)
def test_both_criteria_rank_the_rig_the_same_way_and_a_score_of_zero_is_still_alive(mode):
    model = _gap_rig()
    lines = []
    scores = pruning.data_scores(model, mode, _gap_batches(2), log=lines.append, source="the rig")
    vector = scores["conv"]
    assert torch.argsort(vector, descending=True).tolist() == [3, 4, 2, 1, 0, 5]
    assert bool((vector > 0).all()) and float(vector[2]) < 1e-8               # filters the data scores 0: kept above 0
    assert len(lines) == 1 and lines[0].startswith(f"[eval] cut scores {mode}: ") and lines[0].endswith("(the rig)")
    assert "on 2 train batches in " in lines[0]
    with pytest.raises(ValueError):
        pruning.data_scores(model, "l2", _gap_batches(1))


def test_scores_follow_a_layer_by_name_through_a_resize_of_its_input():
    model = _random(TinyRes)
    plan = _plan(model)
    stream_row = plan[0][1]
    scores = pruning.data_scores(model, "taylor", _batches(2))
    cut = alloc_walk.cut_to(model, plan, {stream_row: 0.5}, SHAPE)              # flag unset: an L1 cut of the stream
    assert cut.conv1.in_channels == 3 and cut.stem.out_channels == 3           # conv1 is a new, narrower-input layer
    assert pruning.bind_scores_by_name(cut, "taylor", scores) == 2              # conv1 and fc; the stream changed width
    assert pruning.scores_bound("taylor") and not pruning.scores_bound("measured")
    assert pruning.has_bound_score(cut.conv1, "taylor") and not pruning.has_bound_score(cut.stem, "taylor")
    assert torch.allclose(pruning.filter_importance(cut.conv1, "taylor").double(), scores["conv1"], atol=1e-6)
    twin = copy.deepcopy(cut)                                                    # ids change, names do not
    assert not pruning.has_bound_score(twin.conv1, "taylor")
    assert pruning.rebind_named_scores(twin) == 2 and pruning.has_bound_score(twin.conv1, "taylor")
    pruning.unbind_scores()
    assert not pruning._TAYLOR_SCORES and not pruning.scores_bound("taylor")


# ------------------------------------------------------------------ cut_to


def test_unset_cuts_exactly_as_before_and_reads_none_of_this(monkeypatch):
    model = _random(TinyRes)
    plan = _plan(model)
    keeps = {row: 0.6 for _group, row in plan}
    monkeypatch.setattr(alloc_walk, "cut_scores", lambda *a, **k: pytest.fail("the flag names no data criterion"))
    monkeypatch.setattr(pruning, "data_scores", lambda *a, **k: pytest.fail("the flag names no data criterion"))
    old = _old_cut_to(model, plan, keeps, SHAPE)
    assert _same_state(alloc_walk.cut_to(model, plan, keeps, SHAPE), old)       # the same survivors, bit for bit
    alloc_walk.bind_cut_calibration(_batches(4))                                # bound batches alone change nothing
    assert _same_state(alloc_walk.cut_to(model, plan, keeps, SHAPE), old)
    monkeypatch.setenv(FLAG, "l1")
    assert _same_state(alloc_walk.cut_to(model, plan, keeps, SHAPE), old)
    monkeypatch.setenv(FLAG, "l2")
    l2 = alloc_walk.cut_to(model, plan, keeps, SHAPE)
    assert alloc_walk.group_widths(l2, [row for _g, row in plan]) == alloc_walk.group_widths(old, [r for _g, r in plan])
    assert not pruning._TAYLOR_SCORES and not pruning._MEASURED_SCORES and not pruning.scores_bound("taylor")
    assert old.stem.out_channels == 4 and old.conv1.out_channels == 3           # the plan did cut


@pytest.mark.parametrize("mode", DATA_MODES)
def test_a_data_criterion_without_bound_batches_is_refused(monkeypatch, mode):
    model = _gap_rig()
    plan = _plan(model)
    row = plan[0][1]
    monkeypatch.setenv(FLAG, mode)
    with pytest.raises(ValueError, match="bind_cut_calibration"):
        alloc_walk.cut_to(model, plan, {row: 0.4}, GAP_SHAPE)
    with pytest.raises(ValueError, match="bind_cut_calibration"):
        alloc_walk.cut_scores(model, plan, mode)
    with pytest.raises(ValueError, match="bind_cut_calibration"):
        alloc_walk._group_magnitudes(plan[0][0])                                # the magnitude kinds' scores too
    assert _same_state(alloc_walk.cut_to(model, plan, {}, GAP_SHAPE), model)    # a call that cuts nothing ranks nothing
    key = CALIB if mode == "taylor" else MEASURED
    alloc_walk.bind_cut_calibration(_gap_batches(2))
    monkeypatch.setenv(key, "3")                                                # more batches than are bound
    with pytest.raises(ValueError, match=f"{key}=3"):
        alloc_walk.cut_to(model, plan, {row: 0.4}, GAP_SHAPE)
    monkeypatch.setenv(key, "2")
    assert alloc_walk.cut_to(model, plan, {row: 0.4}, GAP_SHAPE).conv.out_channels == 2
    alloc_walk.bind_cut_calibration(None)                                       # unbound again: refused again
    assert alloc_walk.cut_calibration() is None
    with pytest.raises(ValueError, match="bind_cut_calibration"):
        alloc_walk.cut_to(model, plan, {row: 0.4}, GAP_SHAPE)


@pytest.mark.parametrize("mode", DATA_MODES)
def test_a_data_criterion_keeps_other_channels_at_the_width_l1_leaves(monkeypatch, mode):
    model = _gap_rig()
    plan = _plan(model)
    row = plan[0][1]
    l1 = alloc_walk.cut_to(model, plan, {row: 0.4}, GAP_SHAPE)
    assert _survivors(l1.conv) == [1, 2]                                         # L1: the two largest filters
    alloc_walk.bind_cut_calibration(_gap_batches(4))
    monkeypatch.setenv(FLAG, mode)
    cut = alloc_walk.cut_to(model, plan, {row: 0.4}, GAP_SHAPE)
    assert _survivors(cut.conv) == [3, 4]                                        # the two the loss depends on
    assert cut.conv.out_channels == cut.bn.num_features == cut.fc.in_features == l1.conv.out_channels == 2
    assert _same_state(model, _gap_rig())                                        # the origin is untouched
    assert not pruning.scores_bound(mode) and not pruning._TAYLOR_SCORES and not pruning._MEASURED_SCORES


@pytest.mark.parametrize("mode", DATA_MODES)
def test_the_stream_of_two_producers_is_cut_by_the_data_scores(monkeypatch, mode):
    model = _stream_rig()
    plan = _plan(model)
    row = plan[0][1]
    l1 = alloc_walk.cut_to(model, plan, {row: 0.4}, GAP_SHAPE)
    assert _survivors(l1.stem) == [1, 2]
    alloc_walk.bind_cut_calibration(_gap_batches(4))
    monkeypatch.setenv(FLAG, mode)
    cut = alloc_walk.cut_to(model, plan, {row: 0.4}, GAP_SHAPE)
    assert _survivors(cut.stem) == [3, 4]
    assert cut.stem.out_channels == cut.conv2.out_channels == cut.bn2.num_features == 2     # both producers
    assert cut.conv1.in_channels == cut.fc.in_features == 2                                 # and both readers


@pytest.mark.parametrize("build", [TinyRes, TinyChain, TinyMobile])
@pytest.mark.parametrize("mode", DATA_MODES)
def test_every_data_criterion_cuts_the_plans_widths(monkeypatch, mode, build):
    model = _random(build)
    plan = _plan(model)
    rows = [row for _group, row in plan]
    keeps = {row: 0.6 for row in rows}
    l1 = alloc_walk.cut_to(model, plan, keeps, SHAPE)
    l1_widths = alloc_walk.group_widths(l1, rows)
    before = copy.deepcopy(model.state_dict())
    alloc_walk.bind_cut_calibration(_batches(4))
    monkeypatch.setenv(FLAG, mode)
    cut = alloc_walk.cut_to(model, plan, keeps, SHAPE)
    assert alloc_walk.group_widths(cut, rows) == l1_widths                      # only the survivors can differ
    assert all(l1_widths[row] < int(group.width) for group, row in plan)        # and every group was cut
    assert utils.calc_num_parameters(cut) == utils.calc_num_parameters(l1)
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)               # the origin: weights and BN statistics
    assert all(len(module._forward_pre_hooks) == 0 for module in model.modules())
    assert not model.training and all(p.grad is None for p in model.parameters())


# ------------------------------------------------------------------ once per origin, by name


@pytest.mark.parametrize("mode", DATA_MODES)
def test_a_loop_of_cuts_scores_the_origin_once(monkeypatch, mode):
    model = _random(TinyRes)
    plan = _plan(model)
    rows = [row for _group, row in plan]
    calls, lines = [], []
    real = pruning.data_scores
    monkeypatch.setattr(pruning, "data_scores", lambda *a, **k: (calls.append(a[1]), real(*a, **k))[1])
    monkeypatch.setattr(utils, "print_flush", lambda *a, **k: lines.append(" ".join(str(x) for x in a)))
    alloc_walk.bind_cut_calibration(_batches(4))
    monkeypatch.setenv(FLAG, mode)
    cuts = [alloc_walk.cut_to(model, plan, {row: keep for row in rows}, SHAPE) for keep in (0.8, 0.6, 0.4, 0.6)]
    assert calls == [mode]                                                      # one computation for the four cuts
    scored = [line for line in lines if line.startswith(f"[eval] cut scores {mode}: ")]
    assert len(scored) == 1 and "one-shot cuts of TinyRes" in scored[0]         # and one line saying so
    assert f"on {4 if mode == 'taylor' else 2} train batches" in scored[0]      # each criterion's own default count
    if mode == "measured":
        assert scored[0].startswith("[eval] cut scores measured: 11 channels of 2 groups ")
    assert _same_state(cuts[1], cuts[3])                                        # the same keeps: the same network


def test_the_scores_are_kept_by_content_a_copy_reads_them_and_changed_weights_do_not(monkeypatch):
    model = _random(TinyRes)
    plan = _plan(model)
    calls = []
    real = pruning.data_scores
    monkeypatch.setattr(pruning, "data_scores", lambda *a, **k: (calls.append(a[1]), real(*a, **k))[1])
    alloc_walk.bind_cut_calibration(_batches(4))
    first = alloc_walk.cut_scores(model, plan, "measured")
    assert alloc_walk.cut_scores(model, plan, "measured") is first and len(calls) == 1
    assert set(first) == {"stem", "conv1", "conv2"}
    twin = copy.deepcopy(model)                                                  # another object, the same network
    assert alloc_walk.cut_scores(twin, _plan(twin), "measured") is first and len(calls) == 1
    with torch.no_grad():
        twin.conv1.weight[0, 0, 0, 0] += 0.5                                     # one weight moves: not that network
    changed = alloc_walk.cut_scores(twin, _plan(twin), "measured")
    assert changed is not first and len(calls) == 2
    assert alloc_walk.cut_scores(twin, _plan(twin), "measured") is changed and len(calls) == 2
    back = alloc_walk.cut_scores(model, plan, "measured")                        # one origin is kept at a time
    assert len(calls) == 3 and all(torch.allclose(back[name], first[name], atol=1e-6) for name in first)
    held = alloc_walk.cut_scores(twin, _plan(twin), "measured")
    assert len(calls) == 4
    with torch.no_grad():
        twin.bn1.running_mean.add_(0.25)                                         # a BatchNorm statistic counts too
    moved = alloc_walk.cut_scores(twin, _plan(twin), "measured")
    assert moved is not held and len(calls) == 5
    alloc_walk.bind_cut_calibration(_batches(4))                                 # the same draw made again: kept
    assert alloc_walk.cut_scores(twin, _plan(twin), "measured") is moved and len(calls) == 5
    alloc_walk.bind_cut_calibration(_batches(4, seed=7))                         # other batches: scored again
    assert alloc_walk.cut_scores(twin, _plan(twin), "measured") is not moved and len(calls) == 6
    assert set(alloc_walk.cut_scores(twin, _plan(twin), "taylor")) == {"stem", "conv1", "conv2", "fc"}
    assert len(calls) == 7 and calls[-1] == "taylor"                             # and each criterion has its own


def test_measured_adds_the_groups_a_later_plan_names(monkeypatch):
    model = _random(TinyRes)
    plan = _plan(model)
    calls = []
    real = pruning.data_scores
    monkeypatch.setattr(pruning, "data_scores", lambda *a, **k: (calls.append(len(k["layers"])), real(*a, **k))[1])
    alloc_walk.bind_cut_calibration(_batches(2))
    first = alloc_walk.cut_scores(model, plan[1:], "measured")
    assert set(first) == {"conv1"} and calls == [1]
    second = alloc_walk.cut_scores(model, plan, "measured")
    assert second is first and set(second) == {"conv1", "stem", "conv2"} and calls == [1, 1]
    assert alloc_walk.cut_scores(model, plan, "measured") is first and calls == [1, 1]


# ------------------------------------------------------------------ the magnitude kinds


@pytest.mark.parametrize("mode", DATA_MODES)
def test_the_magnitude_kinds_read_the_data_scores(monkeypatch, mode):
    model = _random(TinyRes)
    plan = _plan(model)
    alloc_walk.bind_cut_calibration(_batches(4))
    monkeypatch.setenv(FLAG, mode)
    pruning.bind_scores_by_name(model, mode, alloc_walk.cut_scores(model, plan, mode))
    for group, _row in plan:
        got = alloc_walk._group_magnitudes(group)
        assert got == pruning.group_importance(group, mode).tolist() and len(got) == int(group.width)
        assert min(got) > 0.0 and got != pruning.group_importance(group, "l1").tolist()
    pruning.unbind_scores()
    bound = []
    real = alloc_walk._group_magnitudes
    monkeypatch.setattr(alloc_walk, "_group_magnitudes",
                        lambda group: (bound.append(pruning.scores_bound(mode)), real(group))[1])
    widths, info = alloc_walk.plan_targets(model, None, SHAPE, "global_mag", 0.6)
    assert bound == [True, True]                                                # read with the scores bound
    assert not pruning.scores_bound(mode) and not pruning._TAYLOR_SCORES and not pruning._MEASURED_SCORES
    assert info["kind"] == "global_mag" and set(widths) == {row for _group, row in plan}


# ------------------------------------------------------------------ a rolled-back cut, and the walk's cut


def test_a_rolled_back_cut_still_ranks_by_the_bound_scores(monkeypatch):
    model = _random(TinyRes)
    row = _plan(model)[1][1]                                                     # the block's inner group: conv1
    mwr = ModelWithRows(copy.deepcopy(model))
    order = torch.argsort(pruning.filter_importance(mwr.model.conv1, "l1"), descending=True)
    vector = torch.zeros(5, dtype=torch.float64)
    vector[order] = torch.arange(1, 6, dtype=torch.float64) / 5.0               # the reverse of L1's order
    want = sorted(order[2:].tolist())                                            # the three L1 ranks lowest
    monkeypatch.setattr(network_env, "dummy_forward_ok", lambda *a, **k: False)  # every structural edit rolls back
    pruning.bind_scores_by_name(mwr.model, "measured", {"conv1": vector})
    out = network_env.prune_current_model(mwr, 0.6, row, quiet=True, record=False, input_shape=SHAPE,
                                          importance="measured")
    assert out.last_prune_outcome["mode"] == "masked" and out.model.conv1.out_channels == 5
    alive = out.model.conv1.weight.detach().reshape(5, -1).abs().sum(dim=1) > 0
    assert torch.nonzero(alive).flatten().tolist() == want != sorted(order[:3].tolist())


def _walk_rig():
    """``ResidualNet`` whose inner group (``block.conv1``, read by ``block.conv2``) is tagged 1..16 in ``bn1.bias``,
    so the survivors of a cut can be read off; filters 0-7 are dense, filters 8-15 one spike each."""
    torch.manual_seed(0)
    model = ResidualNet().eval()
    w = torch.zeros(16, 16 * 9)
    for i in range(8):
        w[i] = 1.0 + 0.01 * i
        w[8 + i, 0] = 20.0 + i
    with torch.no_grad():
        model.block.conv1.weight.copy_(w.view(16, 16, 3, 3))
        model.block.bn1.weight.fill_(1.0)
        model.block.bn1.bias.copy_(torch.arange(1, 17).float())
    return model


def _conv1_row(model):
    for group, row in _plan(model):
        if any(p is model.block.conv1 for p in group.producers):
            return row
    raise AssertionError("no group produced by block.conv1")


def _walk_survivors(model):
    return (model.block.bn1.bias.detach().round().long() - 1).tolist()


@pytest.mark.parametrize("mode", DATA_MODES)
def test_the_walks_cut_scores_the_model_it_cuts_on_train_batches(monkeypatch, mode):
    monkeypatch.setenv("SPECTRA_FIXED_TARGET", "1")
    monkeypatch.setenv(FLAG, mode)
    monkeypatch.setenv(CALIB, "2")                                               # the tiny train loader holds two batches
    lines = []
    monkeypatch.setattr(utils, "print_flush", lambda *a, **k: lines.append(" ".join(str(x) for x in a)))
    model = _walk_rig()
    row = _conv1_row(model)
    batches = group_sensitivity.calibration_batches(_tiny_loader(), 2, "cpu")   # the loader's first two train batches
    twin = copy.deepcopy(model)
    vector = pruning.data_scores(twin, mode, batches, layers=[twin.block.conv1])["block.conv1"].to(torch.float32)
    want = sorted(torch.topk(vector, 8).indices.tolist())
    env, _ = _target_env(model, target=0.05, accs=[0.9] * 5)
    env.row_idx = row + 1
    env.step(0.5, ranking="l1")                                                  # the flag wins over the action's ranking
    assert _walk_survivors(env.current_model) == want
    assert env.current_model.block.conv1.out_channels == 8                       # the width an L1 cut leaves
    scored = [line for line in lines if line.startswith(f"[eval] cut scores {mode}: ")]
    assert len(scored) == 1 and f"(walk step 0, row {row})" in scored[0] and "on 2 train batches in " in scored[0]
    assert [line for line in lines if line.startswith("[eval] cut importance: ")] == [
        f"[eval] cut importance: {mode} (SPECTRA_CUT_IMPORTANCE), 2 calibration train batches "
        f"({CALIB if mode == 'taylor' else MEASURED})"]
    assert not pruning.scores_bound(mode) and not pruning._TAYLOR_SCORES and not pruning._MEASURED_SCORES


def test_the_walk_refuses_a_data_criterion_it_cannot_score(monkeypatch):
    model = _walk_rig()
    env, _ = _target_env(model, target=0.05, accs=[0.9])
    with pytest.raises(ValueError, match=f"{CALIB}=4"):                         # the default 4; the loader holds 2
        env._bind_cut_scores("taylor", model.block.conv1, 0)
    env.train_loader = None
    with pytest.raises(ValueError, match="no train loader"):
        env._bind_cut_scores("measured", model.block.conv1, 0)
    assert not pruning.scores_bound("taylor") and not pruning.scores_bound("measured")


def test_unset_leaves_the_actions_own_taylor_binding_as_it_was(monkeypatch):
    monkeypatch.setenv("SPECTRA_FIXED_TARGET", "1")
    calls = []
    real = pruning.bind_taylor_scores
    monkeypatch.setattr(pruning, "bind_taylor_scores",
                        lambda *a, **k: (calls.append((len(a), sorted(k))), real(*a, **k))[1])
    monkeypatch.setattr(pruning, "data_scores", lambda *a, **k: pytest.fail("the flag is unset"))
    model = _walk_rig()
    env, _ = _target_env(model, target=0.05, accs=[0.9] * 5)
    env.row_idx = _conv1_row(model) + 1
    env.step(0.5, ranking="taylor")
    assert calls == [(3, [])]                                                    # (model, train loader, device): one batch
    assert env.current_model.block.conv1.out_channels < 16
