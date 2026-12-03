"""
DEPTH (1 Dec 2026; ``src/depth_prune.py`` and its hooks in ``src/alloc_walk.py``; every flag default off): whole residual
blocks removed before the width rule plans.

* ``depth_prune.removable_blocks``: the identity-shortcut residual blocks of each family, found structurally (thin
  ResNet-20 / -56, MobileNetV2, akamaster ResNet-20 option A; none in VGG-16-BN and DenseNet-40);
* ``depth_prune.remove_blocks``: the reduced network keeps its output shape, its FLOPs and params add up, it is the
  network with those branches at zero, and the cut walk's tools, the final fine-tune and a state-dict round trip take it;
* ``depth_prune.lesion_scores`` / ``pick_blocks``: the score (with the rule's BatchNorm recalibration) and the greedy choice;
* ``SPECTRA_DEPTH_SHARE`` on the eval line of T1's held-out cells: the blocks stay within the share, the rule plans the
  reduced network to the same final FLOPs, the walk lands on the target, every reported ratio is a share of the origin;
  once on a scripted env and once through ``runner.evaluate_model`` itself, from ``reset`` to the final fine-tune;
* ``SPECTRA_DEPTH_BLOCKS`` with ``SPECTRA_ALLOC_KIND=widths`` on the saved plan lands on the same network, bit for bit;
* the refusals, and with the flags unset (or the share at 0) the plan, its lines and its records are the flag-off ones.

CPU only. Zoo checkpoints from /home/paretsky/spectra_pretrained_networks (SPECTRA_ZOO_DIR; a test is skipped where
its checkpoint is not mounted) and tiny random batches.
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m pytest -q tests/test_depth.py
"""

import contextlib
import copy
import json
import os
import random
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.test_pruning import _init_static_conf  # noqa: E402

_init_static_conf()

from NetworkFeatureExtraction.src.ModelWithRows import ModelWithRows  # noqa: E402
from src import alloc_walk, depth_prune, plan_agent, traj_models  # noqa: E402
import src.group_sensitivity as group_sensitivity  # noqa: E402
import src.recovery_edits as recovery_edits  # noqa: E402
import src.run_recorder as recorder  # noqa: E402
import src.utils as utils  # noqa: E402
import a2c_agent_reinforce_runner as runner  # noqa: E402
from src.Configuration.StaticConf import StaticConf  # noqa: E402
from src.NetworkEnv import EVAL_TEST, NetworkEnv, prune_current_model  # noqa: E402
from tests.test_v10_fixed_target import _target_env, _tiny_loader  # noqa: E402

SHAPE = (3, 32, 32)
RATES = {0: 1.0, 1: 0.9, 2: 0.8, 3: 0.7, 4: 0.6}
TARGET = 0.20
LABEL = "size_flop0.20"
ZOO = Path(os.environ.get("SPECTRA_ZOO_DIR", "/home/paretsky/spectra_pretrained_networks"))
# name: (checkpoint, instantiation script, factory, classes, removable blocks)
NETS = {
    "thin_r20": ("resnet20-width8_cifar100_thin-res-net_60.09_0.072_10.72.pt", "thin_res_net.py", "resnet20", 100, 7),
    "thin_r56": ("resnet56-width8_cifar100_thin-res-net_70.73_0.218_32.64.pt", "thin_res_net.py", "resnet56", 100, 25),
    "mbv2_x1": ("mobilenet-v2x1_cifar100_chenyaofo_74.2_2.35_176.18.pt", "mobilenetv2_chenyaofo.py", "mobilenet_v2x1",
                100, 10),
    "mbv2_x075": ("mobilenet-v2x0.75_cifar100_chenyaofo_73.61_1.48_118.86.pt", "mobilenetv2_chenyaofo.py",
                  "mobilenet_v2x075", 100, 10),
    "aka_r20": ("resnet20_cifar10_akamaster_91.73_0.27.th", "resnet_akamaster_a.py", "resnet20", 10, 7),
    "vgg16_bn": ("vgg16_bn_cifar100_chenyaofo_74_15.3_627.54.pt", "vgg_chenyaofo.py", "vgg16_bn", 100, 0),
    "densenet40": ("densenet40_cifar100_densenet-cifar_70.25_0.188_74.44.pt", "densenet_cifar.py", "densenet40", 100, 0),
}
FLAG_PREFIXES = ("SPECTRA_ALLOC_", "SPECTRA_PLAN_", "SPECTRA_FIXED_TARGET", "SPECTRA_EVAL_", "SPECTRA_MIN_WIDTH",
                 "SPECTRA_GROUP_ONCE", "SPECTRA_STEM_ROWS", "SPECTRA_WIDTH_LADDER", "SPECTRA_ACTION_", "SPECTRA_PROTECT_STREAMS",
                 "SPECTRA_FORTIFY", "SPECTRA_SENS_", "SPECTRA_CUT_RANK", "SPECTRA_DEPTH_", "SPECTRA_STATE_SENS")
# the eval line of T1's held-out cells: the alloc walk on a FLOPs budget to a fixed FLOPs target of 0.20, the walk's width
# floor, the grid rounding (group-once as the registered cells walk)
CELL_ENV = {"SPECTRA_EVAL_POLICY": "alloc", "SPECTRA_ALLOC_BUDGET": "flops", "SPECTRA_FIXED_TARGET": "1",
            "SPECTRA_FIXED_TARGET_METRIC": "flop", "SPECTRA_EVAL_SIZE_POINTS": "flop:0.20", "SPECTRA_PLAN_MIN_WIDTH": "walk",
            "SPECTRA_ALLOC_GRID_ROUND": "1", "SPECTRA_GROUP_ONCE_PER_PASS": "1"}
RULE = {"SPECTRA_ALLOC_KIND": "sens_thresh", "SPECTRA_SENS_BN_RECAL": "2"}   # the strongest rule's line, on two tiny batches
_LOADED, _WALKS = {}, {}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith(FLAG_PREFIXES):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(recorder, "record", lambda *a, **k: None)
    yield


# ------------------------------------------------------------------ helpers


def _net(name):
    """A copy of zoo checkpoint ``name``, loaded once through the production loader, in eval mode."""
    if name not in _LOADED:
        file, script, arch, classes, _count = NETS[name]
        path = ZOO / file
        if not path.is_file():
            pytest.skip(f"the zoo checkpoint {path} is not mounted here")
        if not (ROOT / "spectra_models_instantiation" / script).is_file():
            pytest.skip(f"spectra_models_instantiation/{script} is not in this tree")
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(utils, "print_flush", lambda *a, **k: None)
            _LOADED[name] = utils.load_model_from_script(
                arch, "cifar100" if classes == 100 else "cifar10", str(ROOT / "spectra_models_instantiation" / script),
                str(path), {}, num_classes=classes, input_shape=SHAPE).cpu().eval()
    return copy.deepcopy(_LOADED[name])


def _names(model, shape=SHAPE):
    return [block["name"] for block in depth_prune.removable_blocks(model, shape)]


def _batches(n=2, size=8, classes=10, seed=3):
    gen = torch.Generator().manual_seed(seed)
    return [(torch.randn(size, *SHAPE, generator=gen), torch.randint(0, classes, (size,), generator=gen)) for _ in range(n)]


def _x(batch=2, seed=0):
    return torch.randn(batch, *SHAPE, generator=torch.Generator().manual_seed(seed))


def _last_norm(block):
    """The BatchNorm that ends a block's branch (the last one registered in these families)."""
    return [m for m in block.modules() if isinstance(m, nn.BatchNorm2d)][-1]


def _rng():
    return random.getstate(), np.random.get_state()[1].tolist(), torch.get_rng_state().tolist()


@contextlib.contextmanager
def _cell(flags):
    """The cell's flags plus ``flags`` in a clean environment; the lines printed and the records made."""
    with pytest.MonkeyPatch.context() as mp:
        for key in list(os.environ):
            if key.startswith(FLAG_PREFIXES):
                mp.delenv(key, raising=False)
        for key, value in {**CELL_ENV, **flags}.items():
            mp.setenv(key, str(value))
        lines, records = [], []
        mp.setattr(utils, "print_flush", lambda s, *a, **k: lines.append(str(s)))
        mp.setattr(recorder, "record", lambda event, **k: records.append((event, k)))
        yield mp, lines, records


def _env(origin, seed=1, target=TARGET, loader=None):
    """A ``NetworkEnv`` on a copy of ``origin`` that really cuts (recovery skipped, val scripted), as the eval's ``reset``
    leaves it for a FLOPs target: the origin's params and FLOPs, the env's own group-once lock and landing."""
    torch.manual_seed(seed)
    model = copy.deepcopy(origin)
    env, _seen = _target_env(model, target=target, accs=[0.9] * 4000, passes=6)
    del env._register_group_lock
    env.conf.compression_rates_dict = RATES
    env.conf.seed = seed
    if loader is not None:
        env.train_loader = loader
    env.original_flops = utils.calc_flops(model, SHAPE)
    env.data_dict = {env.selected_net_path: (copy.deepcopy(origin), None)}
    return env


def _plan(origin, flags, seed=1, env=None):
    """``alloc_walk._state`` on the cell's line plus ``flags``: the plan as the walk's first decision makes it.
    ``(env, entry, lines, records)``."""
    with _cell(flags) as (_mp, lines, records):
        env = env if env is not None else _env(origin, seed)
        entry = alloc_walk._state(env)
    return env, entry, lines, records


def _walk(origin, flags, seed=1, limit=800):
    """The cell's walk as the runner loops it (the legal mask, then ``alloc_walk.action``, then ``env.step``):
    ``(env, lines, records, done)``."""
    with _cell(flags) as (_mp, lines, records):
        env = _env(origin, seed)
        done, steps = False, 0
        while not done and steps < limit:
            legal = env.legal_action_mask(device="cpu")
            pick = int(alloc_walk.action(env, legal, RATES, "cpu").item())
            assert bool(legal[pick])
            _, _, done = env.step(RATES[pick])
            steps += 1
        env._steps = steps
    return env, lines, records, done


def _record(records, event):
    found = [fields for name, fields in records if name == event]
    assert len(found) == 1, [name for name, _fields in records]
    return found[0]


def _candidate(env):
    point = {"step": env._steps, "rate": 0.6, "param": float(env.param_ratio()), "flop": float(env.flops_ratio()),
             "val_acc": 0.5, "val_origin": 0.6, "val_dacc_pp": -10.0, "test_acc": 0.5, "test_origin": 0.6,
             "test_dacc_pp": -10.0}
    return {"point": point, "model": copy.deepcopy(env.current_model).cpu(), "key": None}


def _share_walk(tmp_factory):
    """The cell with ``SPECTRA_DEPTH_SHARE=0.25`` on thin ResNet-20 (width 8, CIFAR-100), walked once for the tests that
    read it, with its widths saved as ``SPECTRA_EVAL_SAVE_WIDTHS`` saves them."""
    if "share" not in _WALKS:
        origin = _net("thin_r20")
        flags = {**RULE, "SPECTRA_DEPTH_SHARE": "0.25"}
        env, lines, records, done = _walk(origin, flags)
        folder = str(tmp_factory.mktemp("depth_widths"))
        with _cell(flags) as (_mp, saved, _records):
            meta = alloc_walk.save_widths(env, env.selected_net_path, LABEL, _candidate(env), folder)
        stem = os.path.join(folder, f"{os.path.basename(env.selected_net_path)}__{LABEL}")
        _WALKS["share"] = types.SimpleNamespace(origin=origin, env=env, lines=lines, records=records, done=done, meta=meta,
                                                saved=saved, plan=stem + "__plan.json", meta_path=stem + "__meta.json")
    return _WALKS["share"]


# ------------------------------------------------------------------ flags


def test_flags_are_off_by_default_and_refuse_what_they_cannot_read(monkeypatch):
    assert depth_prune.share() == 0.0 and depth_prune.listed() is None and not depth_prune.enabled()
    assert depth_prune.score_kind() == "lesion"
    for off in ("0", "0.0", " "):
        monkeypatch.setenv("SPECTRA_DEPTH_SHARE", off)
        assert depth_prune.share() == 0.0 and not depth_prune.enabled()
    monkeypatch.setenv("SPECTRA_DEPTH_SHARE", "0.25")
    assert depth_prune.share() == 0.25 and depth_prune.enabled()
    for bad in ("1", "1.5", "-0.1", "nan", "inf", "a quarter"):
        monkeypatch.setenv("SPECTRA_DEPTH_SHARE", bad)
        with pytest.raises(ValueError, match=r"SPECTRA_DEPTH_SHARE=.*expected a float in \[0, 1\)"):
            depth_prune.enabled()
    monkeypatch.delenv("SPECTRA_DEPTH_SHARE")
    monkeypatch.setenv("SPECTRA_DEPTH_BLOCKS", '["layer1.1", "layer3.2"]')
    assert depth_prune.listed() == ["layer1.1", "layer3.2"] and depth_prune.enabled()
    monkeypatch.setenv("SPECTRA_DEPTH_BLOCKS", "[]")
    assert depth_prune.listed() == [] and depth_prune.enabled()            # an explicit empty list: on, nothing removed
    for bad in ("layer1.1", '{"layer1.1": 1}', "[1, 2]", '[""]', '"layer1.1"'):
        monkeypatch.setenv("SPECTRA_DEPTH_BLOCKS", bad)
        with pytest.raises(ValueError, match="SPECTRA_DEPTH_BLOCKS=.*expected a JSON list of block names"):
            depth_prune.enabled()
    monkeypatch.setenv("SPECTRA_DEPTH_BLOCKS", '["layer1.1", "layer1.1"]')
    with pytest.raises(ValueError, match="a block is named twice"):
        depth_prune.enabled()
    monkeypatch.setenv("SPECTRA_DEPTH_BLOCKS", '["layer1.1"]')
    monkeypatch.setenv("SPECTRA_DEPTH_SHARE", "0.25")
    with pytest.raises(ValueError, match="SPECTRA_DEPTH_SHARE and SPECTRA_DEPTH_BLOCKS are both set"):
        depth_prune.enabled()
    monkeypatch.setenv("SPECTRA_DEPTH_SHARE", "0")                         # a share of 0 is off: the list alone
    assert depth_prune.enabled()
    monkeypatch.setenv("SPECTRA_DEPTH_SCORE", "random")
    with pytest.raises(ValueError, match="SPECTRA_DEPTH_SCORE='random': expected one of"):
        depth_prune.score_kind()


# ------------------------------------------------------------------ detection


def _by_the_familys_own_attribute(name, model):
    """The identity-shortcut blocks as each family's own code marks them: the oracle for the structural detection."""
    if name.startswith("thin"):
        return [n for n, m in model.named_modules() if type(m).__name__ == "BasicBlock" and m.downsample is None]
    if name.startswith("aka"):
        return [n for n, m in model.named_modules()
                if type(m).__name__ == "BasicBlock" and next(m.shortcut.children(), None) is None]
    if name.startswith("mbv2"):
        return [n for n, m in model.named_modules() if getattr(m, "use_res_connect", False)]
    return []


@pytest.mark.parametrize("name", list(NETS))
def test_removable_blocks_are_the_identity_shortcut_blocks_of_every_family(name):
    model = _net(name)
    before, rng = alloc_walk.state_digest(model), _rng()
    blocks = depth_prune.removable_blocks(model, SHAPE)
    names = [block["name"] for block in blocks]
    assert len(blocks) == NETS[name][4]
    assert names == _by_the_familys_own_attribute(name, model)             # found by a forward check, not by these names
    assert alloc_walk.state_digest(model) == before and _rng() == rng and not model.training
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())   # the probe's hooks are gone
    assert _names(model, None) == names                                    # without a shape: the probe size finds the same
    modules = dict(model.named_modules())
    assert names == sorted(names, key=list(modules).index)                 # in the order the network runs them
    for block in blocks:
        module = modules[block["name"]]
        assert block["type"] == type(module).__name__ and block["flops"] > 0
        assert block["params"] == sum(p.numel() for p in module.parameters()) > 0
        assert block["channels"] == next(m for m in module.modules() if isinstance(m, nn.Conv2d)).in_channels
    assert json.loads(json.dumps(blocks)) == blocks


def test_a_stage_entry_block_is_never_removable():
    aka = _net("aka_r20")
    entries = [n for n, m in aka.named_modules() if type(m).__name__ == "PadShortcut"]
    assert entries == ["layer2.0.shortcut", "layer3.0.shortcut"]           # option A: the zero-pad shortcuts
    names = _names(aka)
    assert "layer2.0" not in names and "layer3.0" not in names
    thin = _net("thin_r20")
    assert [n for n in _names(thin) if n.endswith(".0")] == ["layer1.0"]   # 8 -> 8 at stride 1: an identity shortcut
    assert thin.layer2[0].downsample is not None and thin.layer3[0].downsample is not None
    for model, bad in ((aka, "layer2.0"), (aka, "layer3.0"), (aka, "layer1"), (aka, "conv1"), (aka, "layer9.0"),
                       (thin, "layer2.0"), (thin, "layer3.0"), (thin, "embed"), (thin, "layer4")):
        with pytest.raises(ValueError, match="is not a removable block of ResNet"):
            depth_prune.remove_blocks(model, [bad])
    mb = _net("mbv2_x075")
    plain = [f"features.{i}" for i, m in enumerate(mb.features) if hasattr(m, "use_res_connect") and not m.use_res_connect]
    assert len(plain) == 7 and not set(plain) & set(_names(mb))
    with pytest.raises(ValueError, match="is not a removable block of MobileNetV2"):
        depth_prune.remove_blocks(mb, [plain[1]])
    with pytest.raises(ValueError, match="is not a removable block of VGG"):
        depth_prune.remove_blocks(_net("vgg16_bn"), ["features"])


class _Res(nn.Module):
    """shortcut(x) + bn(conv(x)), then an optional activation; the shortcut is x or a 1x1 projection."""

    def __init__(self, channels, act=None, proj=False):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.proj = nn.Conv2d(channels, channels, 1, bias=False) if proj else None
        self.act = act

    def forward(self, x):
        out = self.bn(self.conv(x)) + (x if self.proj is None else self.proj(x))
        return out if self.act is None else self.act(out)


class _Rules(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU())
        self.plain = _Res(8)                        # x + branch(x)
        self.relu = _Res(8, nn.ReLU())              # relu(x + branch(x)) on the output of a ReLU
        self.silu = _Res(8, nn.SiLU())              # silu(x + branch(x)): not the identity with the branch at zero
        self.proj = _Res(8, proj=True)              # a projection shortcut at the same shape
        self.twice = _Res(8)                        # one block run twice
        self.stage = nn.Sequential(_Res(8), _Res(8, nn.ReLU()))   # a stage made only of identity-shortcut blocks
        self.head = nn.Linear(8, 4)

    def forward(self, x):
        x = self.proj(self.silu(self.plain(self.relu(self.stem(x)))))      # relu runs before plain
        x = self.stage(self.twice(self.twice(x)))
        return self.head(x.mean((2, 3)))


def test_the_rules_of_detection_on_a_network_built_for_them():
    with torch.random.fork_rng(devices=[]):
        model = _Rules().eval()
    blocks = depth_prune.removable_blocks(model, (3, 8, 8))
    # the order the network runs them, not the order it registers them; a stage's blocks, not the stage
    assert [block["name"] for block in blocks] == ["relu", "plain", "stage.0", "stage.1"]
    assert all(block["type"] == "_Res" and block["channels"] == 8 and block["params"] == 8 * 8 * 9 + 16 for block in blocks)
    reduced = depth_prune.remove_blocks(model, ["plain", "stage.1"])
    assert _names(reduced, (3, 8, 8)) == ["relu", "stage.0"] and reduced(torch.zeros(2, 3, 8, 8)).shape == (2, 4)
    for bad in ("silu", "proj", "twice", "stage", "stem", "head"):
        with pytest.raises(ValueError, match="is not a removable block of _Rules"):
            depth_prune.remove_blocks(model, [bad])


def test_a_shortcut_through_the_blocks_own_batchnorm_is_not_an_identity_shortcut():
    """This tree's ``PreActBlock`` adds relu(bn1(x)) to its branch, not x, behind an empty ``shortcut`` module. A check of
    that attribute would call it an identity shortcut; with the block's parameters at zero it passes nothing."""
    from spectra_models_instantiation import preact_resnet
    with torch.random.fork_rng(devices=[]):
        model = preact_resnet.preact_resnet20(num_classes=10, large_input=False).eval()
    empty = [n for n, m in model.named_modules()
             if type(m).__name__ == "PreActBlock" and next(m.shortcut.children(), None) is None]
    assert len(empty) == 7 and depth_prune.removable_blocks(model, SHAPE) == []
    with pytest.raises(ValueError, match="is not a removable block of PreActResNet"):
        depth_prune.remove_blocks(model, [empty[0]])


# ------------------------------------------------------------------ removal


@pytest.mark.parametrize("name", ["thin_r20", "thin_r56", "mbv2_x075", "aka_r20"])
def test_removal_keeps_the_output_shape_and_the_flops_and_params_add_up(name):
    model = _net(name)
    blocks = depth_prune.removable_blocks(model, SHAPE)
    x = _x()
    with torch.no_grad():
        want = model(x)
    f0, p0, before = utils.calc_flops(model, SHAPE), utils.calc_num_parameters(model), alloc_walk.state_digest(model)
    for picked in ([blocks[0]["name"]], [b["name"] for b in blocks[::2]], [b["name"] for b in blocks]):
        reduced = depth_prune.remove_blocks(model, picked)
        with torch.no_grad():
            got = reduced(x)
        assert got.shape == want.shape and bool(torch.isfinite(got).all())
        held = [b for b in blocks if b["name"] in picked]
        assert utils.calc_flops(reduced, SHAPE) == pytest.approx(f0 - sum(b["flops"] for b in held), rel=1e-12)
        assert utils.calc_num_parameters(reduced) == p0 - sum(b["params"] for b in held)
        gone = tuple(n + "." for n in picked)
        assert all(isinstance(reduced.get_submodule(n), nn.Identity) for n in picked)
        assert type(reduced) is type(model) and not any(m.training for m in reduced.modules())
        assert list(reduced.state_dict()) == [k for k in model.state_dict() if not k.startswith(gone)]
        assert [n for n, _m in reduced.named_modules()] == [n for n, _m in model.named_modules() if not n.startswith(gone)]
        assert _names(reduced) == [b["name"] for b in blocks if b["name"] not in picked]   # the rest is still removable
    assert alloc_walk.state_digest(model) == before                        # the origin is untouched
    assert all(not isinstance(model.get_submodule(b["name"]), nn.Identity) for b in blocks)


@pytest.mark.parametrize("name", ["thin_r20", "mbv2_x075", "aka_r20"])
def test_a_removed_block_is_that_block_with_its_branch_at_zero(name):
    """Removal drops the branch and the offset its last BatchNorm adds: on the inputs the network really gives the block,
    the identity is exactly the block whose last BatchNorm has scale and bias 0."""
    model = _net(name)
    x = _x(batch=4, seed=5)
    for block in _names(model):
        twin = copy.deepcopy(model)
        last = _last_norm(twin.get_submodule(block))
        with torch.no_grad():
            last.weight.zero_()
            last.bias.zero_()
            assert torch.equal(twin(x), depth_prune.remove_blocks(model, [block], check=False)(x))


def test_the_cut_walks_tools_and_a_state_dict_round_trip_take_a_reduced_network(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "print_flush", lambda *a, **k: None)
    for name, picked in (("thin_r20", ["layer1.1", "layer2.2", "layer3.1"]), ("mbv2_x075", ["features.3", "features.9"])):
        origin = _net(name)
        reduced = depth_prune.remove_blocks(origin, picked)
        mwr = ModelWithRows(reduced)
        plan = group_sensitivity.group_plan(mwr)
        rows = [row for _group, row in plan]
        assert 0 < len(rows) < len(group_sensitivity.group_plan(ModelWithRows(copy.deepcopy(origin))))
        if name == "thin_r20":                                             # every planned group is cut for real
            for row in rows:
                cut = prune_current_model(ModelWithRows(copy.deepcopy(reduced)), 0.5, row, quiet=True, record=False,
                                          input_shape=SHAPE, importance="l1")
                assert cut.last_prune_outcome["mode"] == "structural"
        widths0 = alloc_walk.group_widths(reduced, rows)
        cut = alloc_walk.cut_to(reduced, plan, {row: 0.5 for row in rows}, SHAPE).eval()
        widths = alloc_walk.group_widths(cut, rows)
        assert all(widths[row] < widths0[row] for row in rows) and utils.calc_flops(cut, SHAPE) < utils.calc_flops(reduced, SHAPE)
        x = _x()
        with torch.no_grad():
            want, full = cut(x), origin(x)
        assert want.shape == full.shape and bool(torch.isfinite(want).all())
        # the state dict and the arch file of a TRAJ candidate; rebuilt into the template with the same blocks removed
        stem = str(tmp_path / f"{name}__cand")
        assert traj_models.save_candidate(cut, stem, {"step": 3}, {"network": name}) == stem
        state, doc = torch.load(stem + ".pt", map_location="cpu", weights_only=True), traj_models.load_doc(stem)
        again = traj_models.rebuild_from_state_dict(depth_prune.remove_blocks(origin, picked), state, doc["arch"]).eval()
        with torch.no_grad():
            assert torch.equal(again(x), want)
        with pytest.raises(RuntimeError, match="Missing key"):             # the unreduced template still holds the blocks
            traj_models.rebuild_from_state_dict(copy.deepcopy(origin), state, doc["arch"])


def test_the_runners_final_fine_tune_trains_a_reduced_and_cut_network(monkeypatch):
    monkeypatch.setattr(utils, "print_flush", lambda *a, **k: None)
    picked = ["layer1.1", "layer2.2", "layer3.1"]
    reduced = depth_prune.remove_blocks(_net("thin_r20"), picked)
    plan = group_sensitivity.group_plan(ModelWithRows(reduced))
    cut = alloc_walk.cut_to(reduced, plan, {row: 0.5 for _group, row in plan}, SHAPE)
    env = _env(_net("thin_r20"))
    trained = []
    env.create_learning_handler = lambda model: trained.append(model) or NetworkEnv.create_learning_handler(env, model)
    env.test_loader = _tiny_loader(n=8, seed=2)
    records = []
    monkeypatch.setattr(recorder, "record", lambda event, **k: records.append((event, k)))
    point = {"step": 3, "rate": 0.5, "param": 0.3, "flop": 0.3, "val_acc": 0.1, "val_origin": 0.6, "val_dacc_pp": -50.0,
             "test_acc": 0.1, "test_origin": 0.6, "test_dacc_pp": -50.0}
    start = alloc_walk.state_digest(cut)
    acc = runner._final_ft(env, env.selected_net_path, LABEL, {"point": point, "model": cut, "key": None}, 1)
    done = _record(records, "eval_traj_final_ft")
    assert 0.0 <= acc <= 1.0 and done["flop"] == 0.3 and done["epochs"] == 1 and done["label"] == LABEL
    assert alloc_walk.state_digest(cut) == start                           # the candidate is copied; the copy is trained
    assert trained[0] is not cut and alloc_walk.state_digest(trained[0]) != start
    assert alloc_walk.cut_table(trained[0]) == alloc_walk.cut_table(cut)   # the same widths, the blocks still gone
    assert all(isinstance(trained[0].get_submodule(n), nn.Identity) for n in picked)
    assert all(bool(torch.isfinite(p).all()) for p in trained[0].parameters())


# ------------------------------------------------------------------ importance and choice


def test_lesion_scores_read_the_loss_rise_and_recalibrate_as_the_rule_does(monkeypatch):
    model = _net("thin_r20")
    batches, names = _batches(), _names(model)
    before = alloc_walk.state_digest(model)
    scores, base = depth_prune.lesion_scores(model, names, batches)
    assert list(scores) == names and base == group_sensitivity.calib_loss(model, batches)
    for name in names[:3]:
        lesion = depth_prune.remove_blocks(model, [name])
        assert scores[name] == group_sensitivity.calib_loss(lesion, batches) - base
    assert len({round(s, 9) for s in scores.values()}) > 1 and alloc_walk.state_digest(model) == before
    twin = copy.deepcopy(model)                                            # a block whose branch is zero costs nothing
    with torch.no_grad():
        _last_norm(twin.get_submodule(names[4])).weight.zero_()
        _last_norm(twin.get_submodule(names[4])).bias.zero_()
    assert depth_prune.lesion_scores(twin, [names[4]], batches)[0][names[4]] == 0.0

    monkeypatch.setenv("SPECTRA_SENS_BN_RECAL", "2")                       # the rule's measurement: BatchNorm re-estimated
    real, calls = recovery_edits.recalibrate_batchnorm, []

    def spy(net, loader, device, n_batches=8):
        calls.append((net, loader, n_batches))
        return real(net, loader, device, n_batches=n_batches)

    monkeypatch.setattr(recovery_edits, "recalibrate_batchnorm", spy)
    recal, base_recal = depth_prune.lesion_scores(model, names, batches)
    assert len(calls) == len(names) + 1                                    # the base's copy, then every lesion
    assert all(n == 2 and loader is batches and net is not model for net, loader, n in calls)
    assert alloc_walk.state_digest(model) == before                        # the model's own statistics stand
    ref = copy.deepcopy(model)
    real(ref, batches, "cpu", n_batches=2)
    assert base_recal == group_sensitivity.calib_loss(ref, batches) and base_recal != base
    lesion = depth_prune.remove_blocks(model, [names[0]])
    real(lesion, batches, "cpu", n_batches=2)
    assert recal[names[0]] == group_sensitivity.calib_loss(lesion, batches) - base_recal
    assert recal[names[0]] != scores[names[0]]


def test_pick_blocks_takes_the_least_important_within_the_allowance_and_skips_an_overshoot():
    blocks = [{"name": n, "flops": f} for n, f in (("a", 10.0), ("b", 30.0), ("c", 10.0), ("d", 5.0))]
    scores = {"a": 0.3, "b": 0.1, "c": 0.2, "d": float("nan")}
    assert depth_prune.pick_blocks(blocks, scores, 0.0) == []
    assert depth_prune.pick_blocks(blocks, scores, 9.9) == ["d"]           # only the last-ranked one fits
    assert depth_prune.pick_blocks(blocks, scores, 30.0) == ["b"]
    assert depth_prune.pick_blocks(blocks, scores, 25.0) == ["c", "a", "d"]   # b would overshoot: skipped, the next tried
    assert depth_prune.pick_blocks(blocks, scores, 45.0) == ["b", "c", "d"]   # a would overshoot after b and c
    assert depth_prune.pick_blocks(blocks, scores, 1e9) == ["b", "c", "a", "d"]   # increasing score, not finite last
    assert depth_prune.pick_blocks(blocks, {n: 0.0 for n in "abcd"}, 21.0) == ["a", "c"]   # ties: the network's order
    assert depth_prune.pick_blocks(blocks, {"a": -0.5, "b": float("inf"), "c": None, "d": 0.0}, 1e9) == ["a", "d", "b", "c"]


# ------------------------------------------------------------------ apply: the step before the plan


def test_apply_removes_within_the_share_keeps_the_envs_origin_and_puts_the_rng_back():
    origin = _net("thin_r56")
    data = torch.utils.data.TensorDataset(*[torch.cat(part) for part in zip(*_batches(n=4))])
    shuffled = torch.utils.data.DataLoader(data, batch_size=8, shuffle=True)   # its order draws from the global RNG
    with _cell({"SPECTRA_DEPTH_SHARE": "0.25", "SPECTRA_SENS_BN_RECAL": "2"}) as (_mp, lines, _records):
        env = _env(origin, seed=5, loader=shuffled)
        env.original_flops = None                                          # reset left the FLOPs origin for later
        first, rng = env.current_model, _rng()
        record = depth_prune.apply(env, TARGET)
        assert _rng() == rng                                               # every generator is where it was
    blocks = {b["name"]: b for b in record["removable"]}
    f0, p0 = utils.calc_flops(origin, SHAPE), utils.calc_num_parameters(origin)
    assert len(blocks) == 25 and record["mode"] == "share" and record["share"] == 0.25 and record["score"] == "lesion"
    assert record["bn_recal"] == 2 and record["flops0"] == f0 and record["walk_target"] == TARGET
    assert record["allowance"] == pytest.approx(0.25 * f0 * (1.0 - TARGET))
    picked = record["blocks"]
    removed = sum(blocks[n]["flops"] for n in picked)
    assert 4 <= len(picked) <= 6 and removed <= record["allowance"] and record["removed"] == pytest.approx(removed)
    order = sorted(blocks, key=lambda n: (blocks[n]["score"], list(blocks).index(n)))
    assert picked == [n for n in order if n in picked]                     # taken in increasing score
    assert all(blocks[n]["flops"] + removed > record["allowance"] for n in blocks if n not in picked)   # nothing else fits
    # the env holds the reduced network; its origin stays the unreduced one
    assert env.current_model is not first and all(isinstance(env.current_model.get_submodule(n), nn.Identity) for n in picked)
    assert env.original_flops == f0 and env.original_params == p0 and env._ratio_cache == {}
    assert env.flops_ratio() == pytest.approx(record["kept"]) and record["kept"] == pytest.approx((f0 - removed) / f0)
    assert env.param_ratio() == pytest.approx(record["params_kept"]) and 1.0 - 0.25 * (1.0 - TARGET) <= record["kept"] < 1.0
    assert alloc_walk.state_digest(env.data_dict[env.selected_net_path][0]) == alloc_walk.state_digest(origin)
    assert json.loads(json.dumps(record)) == record                        # the record is plain JSON
    head = [line for line in lines if line.startswith("[alloc] depth tiny_r20w4.pt: ")]
    assert len(head) == 1 and "25 removable blocks (25 BasicBlock)" in head[0] and f"removed {len(picked)}: {picked}" in head[0]
    assert "lesion scores with BatchNorm re-estimated over 2 batches" in head[0]
    per_block = [line for line in lines if line.startswith("[alloc] depth tiny_r20w4.pt block ")]
    assert len(per_block) == 25 and sum(line.endswith(": removed") for line in per_block) == len(picked)
    assert [line.split()[4] for line in per_block] == order                # one line per block, least important first


def test_the_shallow_score_takes_blocks_in_the_networks_order_and_still_records_the_lesion_scores():
    origin = _net("thin_r56")
    data = torch.utils.data.TensorDataset(*[torch.cat(part) for part in zip(*_batches(n=4))])
    shuffled = torch.utils.data.DataLoader(data, batch_size=8, shuffle=True)
    records = {}
    for kind in ("lesion", "shallow"):
        with _cell({"SPECTRA_DEPTH_SHARE": "0.25", "SPECTRA_SENS_BN_RECAL": "2", "SPECTRA_DEPTH_SCORE": kind}) as (_mp, lines, _r):
            env = _env(origin, seed=5, loader=shuffled)
            env.original_flops = None
            rng = _rng()
            records[kind] = depth_prune.apply(env, TARGET)
            assert _rng() == rng                                           # every generator is where it was
            if kind == "shallow":
                reduced = env.current_model
    lesion, shallow = records["lesion"], records["shallow"]
    names = [b["name"] for b in shallow["removable"]]
    assert shallow["score"] == "shallow" and shallow["allowance"] == lesion["allowance"]
    assert [b["score"] for b in shallow["removable"]] == [b["score"] for b in lesion["removable"]]   # the same lesion scores
    flops = {b["name"]: b["flops"] for b in shallow["removable"]}
    taken, removed = [], 0.0                                               # the greedy fill in the network's order
    for n in names:
        if removed + flops[n] <= shallow["allowance"] * (1.0 + 1e-9):
            taken.append(n)
            removed += flops[n]
    assert shallow["blocks"] == taken and taken[0] == names[0]           # the shallowest block goes first
    assert shallow["removed"] == pytest.approx(removed) and shallow["blocks"] != lesion["blocks"]
    assert all(isinstance(reduced.get_submodule(n), nn.Identity) for n in taken)


def test_apply_leaves_a_network_without_removable_blocks_as_it_is():
    origin = _net("vgg16_bn")
    with _cell({"SPECTRA_DEPTH_SHARE": "0.5"}) as (_mp, lines, _records):
        env = _env(origin)
        first, rng = env.current_model, _rng()
        record = depth_prune.apply(env, TARGET)
        assert _rng() == rng                                               # no batch was drawn: nothing to score
    assert record["blocks"] == [] and record["removable"] == [] and record["kept"] == 1.0 and record["removed"] == 0.0
    assert env.current_model is first and alloc_walk.state_digest(first) == alloc_walk.state_digest(origin)
    assert lines == ["[alloc] depth tiny_r20w4.pt: no removable block (no residual block with an identity shortcut); "
                     "the network is left as it is"]


def test_apply_on_mobilenetv2_removes_inverted_residuals_and_a_cut_of_the_rest_runs():
    origin = _net("mbv2_x075")
    with _cell({"SPECTRA_DEPTH_SHARE": "0.3"}) as (_mp, lines, _records):
        env = _env(origin)
        record = depth_prune.apply(env, TARGET)
    picked = record["blocks"]
    assert len(record["removable"]) == 10 and 1 <= len(picked) < 10 and record["removed"] <= record["allowance"]
    assert all(origin.get_submodule(n).use_res_connect for n in picked)
    reduced = env.current_model
    plan = group_sensitivity.group_plan(ModelWithRows(reduced))
    cut = alloc_walk.cut_to(reduced, plan, {row: 0.6 for _group, row in plan}, SHAPE).eval()
    with torch.no_grad():
        assert cut(_x()).shape == (2, 100)
    assert utils.calc_flops(cut, SHAPE) < utils.calc_flops(reduced, SHAPE) == pytest.approx(record["flops"])
    assert any("InvertedResidual" in line for line in lines)


# ------------------------------------------------------------------ the eval line of T1's held-out cells


def test_share_on_the_cells_line_removes_within_the_share_and_the_rule_plans_the_rest_to_the_same_flops(tmp_path_factory):
    run = _share_walk(tmp_path_factory)
    env, origin = run.env, run.origin
    f0, p0 = utils.calc_flops(origin, SHAPE), utils.calc_num_parameters(origin)
    planned = _record(run.records, "alloc_plan")
    depth = planned["depth"]
    blocks, left = depth["blocks"], depth["kept"]
    # the blocks: within s D, D = F0 (1 - T)
    assert depth["mode"] == "share" and depth["share"] == 0.25 and depth["bn_recal"] == 2 and len(depth["removable"]) == 7
    assert len(blocks) >= 1 and depth["removed"] <= 0.25 * f0 * (1.0 - TARGET) and depth["allowance"] == pytest.approx(0.2 * f0)
    assert depth["flops0"] == f0 and left == pytest.approx((f0 - depth["removed"]) / f0)
    # the rule: the reduced network, planned to T F0 / F(reduced) less the undershoot, so the final network keeps T F0
    assert depth["target"] == pytest.approx((TARGET - 0.02) / left) and planned["kind"] == "sens_thresh"
    assert planned["target"] == pytest.approx(TARGET - 0.02)                # reported as a share of the origin
    assert abs(planned["kept"] - planned["target"]) <= 0.003               # the rule's own tolerance, on the origin's scale
    reduced = depth_prune.remove_blocks(origin, blocks)
    plan = group_sensitivity.group_plan(ModelWithRows(reduced))
    assert set(planned["rows"]) == {str(row) for _group, row in plan}      # the plan's groups are the reduced network's
    assert len(plan) == len(group_sensitivity.group_plan(ModelWithRows(copy.deepcopy(origin)))) - len(blocks)
    rounded = _record(run.records, "alloc_grid_round")
    assert rounded["walk_target"] == pytest.approx(TARGET) and TARGET - 0.02 <= rounded["kept"] <= TARGET + 1e-9
    # the walk: lands on the target, measured against the origin
    entry = env._alloc_walk[env.selected_net_path]
    assert run.done and not entry["fallback"] and entry["depth"] is depth
    assert not [line for line in run.lines if "strongest legal cut" in line or "WARNING" in line]
    assert TARGET - 0.02 <= env.flops_ratio() <= TARGET + 1e-9
    assert env.original_flops == f0 and env.original_params == p0
    assert env.flops_ratio() == pytest.approx(utils.calc_flops(env.current_model, SHAPE) / f0)
    assert env.param_ratio() == pytest.approx(utils.calc_num_parameters(env.current_model) / p0)
    assert all(isinstance(env.current_model.get_submodule(n), nn.Identity) for n in blocks)
    landing = [line for line in run.lines if line.startswith("fixed target: episode ends at FLOPs x")]
    assert len(landing) == 1 and f"(target x{TARGET:.4f})" in landing[0]
    # the lines
    head = [line for line in run.lines if line.startswith("[alloc] depth tiny_r20w4.pt: ")]
    assert len(head) == 1 and f"removed {len(blocks)}: {blocks}" in head[0]
    assert f"the walk target x0.2000 of the origin is x{TARGET / left:.4f} of the reduced network" in head[0]
    assert len([line for line in run.lines if line.startswith("[alloc] depth tiny_r20w4.pt block ")]) == 7
    line = next(line for line in run.lines if line.startswith("[alloc] tiny_r20w4.pt: sens_thresh"))
    assert f"plan keeps x{planned['kept']:.3f} of the FLOPs (target x0.180 = walk target − 0.02)" in line
    assert f"; depth: {len(blocks)} blocks removed first, FLOPs x{left:.4f} left; the plan's own target is " in line
    grid = next(line for line in run.lines if line.startswith("[alloc] grid round: "))
    assert "(walk target x0.200)" in grid


def test_the_runners_own_eval_loop_takes_a_depth_cell_from_reset_to_the_final_fine_tune(tmp_path):
    """``runner.evaluate_model`` on the cell's line with a share, nothing scripted: the env's real ``reset`` (the origin's
    sizes and accuracies, the state's sensitivity channels, the val memo), the runner's loop with every state encoded,
    the landing, the size point, the saved widths and one epoch of the final fine-tune."""
    origin = _net("thin_r20")
    net = str(tmp_path / "thin_r20w8.pt")
    loaders = (_tiny_loader(), _tiny_loader(n=8, seed=1), _tiny_loader(n=8, seed=2))
    conf = StaticConf.get_instance().conf_values
    flags = {**RULE, "SPECTRA_DEPTH_SHARE": "0.25", "SPECTRA_EVAL_TRAJECTORY": "1", "SPECTRA_EVAL_SIZE_MATCH": "flop:0.20",
             "SPECTRA_EVAL_FINAL_FT_EPOCHS": "1", "SPECTRA_EVAL_FINAL_FT_SIZE_ONLY": "1", "SPECTRA_EVAL_SAVE_WIDTHS": "1",
             "SPECTRA_STATE_SENS": "1", "SPECTRA_EVAL_IDENTITY_MEMO": "1"}
    with _cell(flags) as (mp, lines, records):
        issues = []
        mp.setattr(recorder, "issue", lambda kind, detail="", **k: issues.append((kind, detail)))
        mp.setattr(recorder, "recorder", lambda: types.SimpleNamespace(run_dir=str(tmp_path)))
        mp.setattr(NetworkEnv, "compute_and_log_results", lambda self, *a, **k: None)   # the legacy CSV under ./models
        mp.setattr(conf, "input_dict", {net: (origin, loaders)})
        mp.setattr(conf, "passes", 6)
        mp.setattr(conf, "train_compressed_layer_only", False)
        mp.setattr(conf, "allowed_acc_reduction", 10)
        torch.manual_seed(1)
        runner.evaluate_model(EVAL_TEST, None)
    assert not issues, issues                                              # the loop swallows a failed network into one
    f0, p0 = utils.calc_flops(origin, SHAPE), utils.calc_num_parameters(origin)
    depth = _record(records, "alloc_plan")["depth"]
    blocks, left = depth["blocks"], depth["kept"]
    assert len(blocks) >= 1 and depth["flops0"] == f0 and depth["removed"] <= 0.25 * f0 * (1.0 - TARGET)
    assert _record(records, "episode_reset")["params_m"] == round(p0 / 1e6, 4)     # the origin, as reset read it
    summary = _record(records, "eval_traj_summary")
    first, cuts = summary["points"][0], summary["points"][1:]
    assert first["step"] == -1 and first["param"] == 1.0 and first["flop"] == 1.0   # the origin point: the whole network
    assert cuts and all(point["flop"] < left for point in cuts)            # every cut point is below the reduced network
    point = summary["size_points"][LABEL]
    assert TARGET - 0.02 <= point["flop"] <= TARGET + 1e-9 and 0.0 < point["param"] < depth["params_kept"]
    final = _record(records, "eval_traj_final_ft")
    assert final["label"] == LABEL and final["flop"] == point["flop"] and final["param"] == point["param"]
    assert final["epochs"] == 1 and 0.0 <= final["test_final"] <= 1.0
    name = os.path.basename(net)
    assert any(line.startswith(f"[eval] TRAJ {LABEL} {name} step=") and f"FLOPs x{point['flop']:.3f}" in line for line in lines)
    assert any(line.startswith(f"[eval] TRAJ final_ft {LABEL} {name} step=") for line in lines)
    assert any(line.startswith(f"[alloc] depth {name}: 7 removable blocks") for line in lines)
    meta = json.load(open(tmp_path / "alloc_widths" / f"{name}__{LABEL}__meta.json"))
    assert meta["depth"]["blocks"] == blocks and meta["flop"] == point["flop"] and meta["kind"] == "sens_thresh"
    cut = json.load(open(tmp_path / "alloc_widths" / f"{name}__{LABEL}__cut.json"))
    assert cut and not [n for n in cut if n.startswith(tuple(b + "." for b in blocks))]   # the removed blocks hold no layer
    assert alloc_walk.state_digest(origin) == alloc_walk.state_digest(_net("thin_r20"))   # the config's network is untouched


def test_the_saved_widths_carry_the_blocks_and_the_widths_replay_lands_on_the_same_network(tmp_path_factory):
    run = _share_walk(tmp_path_factory)
    env0, meta = run.env, run.meta
    depth = _record(run.records, "alloc_plan")["depth"]
    blocks = depth["blocks"]
    assert meta is not None and meta["depth"] == depth and json.load(open(run.meta_path))["depth"]["blocks"] == blocks
    assert f"after {len(blocks)} blocks removed: {blocks}" in run.saved[-1]
    table = json.load(open(run.plan))
    reduced = depth_prune.remove_blocks(run.origin, blocks)
    assert set(table) <= {n for n, m in reduced.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))}
    assert len(meta["groups"]) == len(group_sensitivity.group_plan(ModelWithRows(reduced)))
    assert meta["state_sha1"] == alloc_walk.state_digest(env0.current_model)
    targets = env0._alloc_walk[env0.selected_net_path]["widths"]
    flags = {"SPECTRA_ALLOC_KIND": "widths", "SPECTRA_ALLOC_WIDTHS": run.plan, "SPECTRA_DEPTH_BLOCKS": json.dumps(blocks)}
    env, lines, records, done = _walk(run.origin, flags, seed=11)
    entry = env._alloc_walk[env.selected_net_path]
    assert done and not entry["fallback"] and entry["widths"] == targets   # the walk aims at the same widths
    assert alloc_walk.cut_table(env.current_model) == alloc_walk.cut_table(env0.current_model)
    assert alloc_walk.state_digest(env.current_model) == alloc_walk.state_digest(env0.current_model)   # bit for bit
    assert env.flops_ratio() == env0.flops_ratio() and env.param_ratio() == env0.param_ratio() and env._steps == env0._steps
    again = _record(records, "alloc_plan")["depth"]
    assert again["mode"] == "blocks" and again["blocks"] == blocks and again["share"] is None and again["score"] is None
    assert again["kept"] == depth["kept"] and all(b["score"] is None for b in again["removable"])
    assert next(line for line in lines if line.startswith("[alloc] grid round: ")).startswith("[alloc] grid round: 0 groups")
    assert "SPECTRA_DEPTH_BLOCKS names the blocks" in next(line for line in lines if line.startswith("[alloc] depth "))
    assert not [line for line in lines if line.startswith("[alloc] depth tiny_r20w4.pt block ")]   # no scores: no block lines


def test_the_blocks_replay_under_the_same_rule_plans_the_same_widths(tmp_path_factory):
    run = _share_walk(tmp_path_factory)
    blocks = _record(run.records, "alloc_plan")["depth"]["blocks"]
    env, entry, _lines, records = _plan(run.origin, {**RULE, "SPECTRA_DEPTH_BLOCKS": json.dumps(blocks)}, seed=3)
    assert entry["widths"] == run.env._alloc_walk[run.env.selected_net_path]["widths"]
    planned, first = _record(records, "alloc_plan"), _record(run.records, "alloc_plan")
    assert planned["kept"] == first["kept"] and planned["rows"] == first["rows"] and planned["target"] == first["target"]


def test_a_share_of_zero_and_unset_flags_are_the_flag_off_plan(monkeypatch):
    origin = _net("thin_r20")
    monkeypatch.setattr(depth_prune, "apply", lambda *a, **k: pytest.fail("DEPTH ran with its flags off"))
    monkeypatch.setattr(depth_prune, "reapply", lambda *a, **k: pytest.fail("DEPTH ran with its flags off"))
    digest = alloc_walk.state_digest(origin)
    for rule, variants in ((RULE, ({"SPECTRA_DEPTH_SHARE": "0"},)),
                           ({"SPECTRA_ALLOC_KIND": "uniform"}, ({"SPECTRA_DEPTH_SHARE": "0.0", "SPECTRA_DEPTH_SCORE": "lesion"},
                                                              {"SPECTRA_DEPTH_SHARE": "", "SPECTRA_DEPTH_BLOCKS": ""}))):
        env0, entry0, lines0, records0 = _plan(origin, dict(rule))
        assert alloc_walk.state_digest(env0.current_model) == digest and "depth" not in entry0
        assert not [line for line in lines0 if "depth" in line] and "depth" not in _record(records0, "alloc_plan")
        assert [event for event, _fields in records0] == ["alloc_plan", "alloc_grid_round"]
        for flags in variants:
            env, entry, lines, records = _plan(origin, {**rule, **flags})
            assert entry == entry0 and lines == lines0 and records == records0
            assert alloc_walk.state_digest(env.current_model) == digest


# ------------------------------------------------------------------ refusals and guards


def test_a_params_budget_both_flags_and_a_block_that_is_not_removable_are_refused():
    origin = _net("thin_r20")
    with pytest.raises(ValueError, match="need SPECTRA_ALLOC_BUDGET=flops"):
        _plan(origin, {"SPECTRA_ALLOC_KIND": "uniform", "SPECTRA_DEPTH_SHARE": "0.25", "SPECTRA_ALLOC_BUDGET": "params",
                       "SPECTRA_FIXED_TARGET_METRIC": "param", "SPECTRA_EVAL_SIZE_POINTS": "param:0.20"})
    with pytest.raises(ValueError, match="need SPECTRA_ALLOC_BUDGET=flops"):
        _plan(origin, {"SPECTRA_ALLOC_KIND": "uniform", "SPECTRA_DEPTH_BLOCKS": '["layer1.1"]', "SPECTRA_ALLOC_BUDGET": "params"})
    with pytest.raises(ValueError, match="SPECTRA_DEPTH_SHARE and SPECTRA_DEPTH_BLOCKS are both set"):
        _plan(origin, {"SPECTRA_ALLOC_KIND": "uniform", "SPECTRA_DEPTH_SHARE": "0.25", "SPECTRA_DEPTH_BLOCKS": '["layer1.1"]'})
    for bad in ("layer2.0", "layer1", "layer7.3"):                         # a projection block, a stage, no such module
        with pytest.raises(ValueError, match=f"SPECTRA_DEPTH_BLOCKS: '{bad}' is not a removable block of tiny_r20w4.pt"):
            _plan(origin, {"SPECTRA_ALLOC_KIND": "uniform", "SPECTRA_DEPTH_BLOCKS": json.dumps(["layer1.1", bad])})
    every = json.dumps(_names(origin))                                     # all seven blocks leave x0.2009 of the FLOPs
    with pytest.raises(ValueError, match="at or under the walk target x0.3000; nothing is left for the width rule"):
        _plan(origin, {"SPECTRA_ALLOC_KIND": "uniform", "SPECTRA_DEPTH_BLOCKS": every}, env=_env(origin, target=0.3))
    with pytest.raises(ValueError, match="SPECTRA_DEPTH_SCORE='magnitude': expected one of"):
        _plan(origin, {"SPECTRA_ALLOC_KIND": "uniform", "SPECTRA_DEPTH_SHARE": "0.25", "SPECTRA_DEPTH_SCORE": "magnitude"})
    with _cell({"SPECTRA_DEPTH_BLOCKS": '["layer1.1"]'}):                  # only the origin: a network already cut is refused
        env = _env(origin)
        plan = group_sensitivity.group_plan(ModelWithRows(env.current_model))
        env.current_model = alloc_walk.cut_to(env.current_model, plan, {plan[3][1]: 0.5}, SHAPE)
        with pytest.raises(RuntimeError, match="blocks are removed from the origin, and the env's network is already cut"):
            depth_prune.apply(env, TARGET)


def test_an_empty_list_and_a_share_too_small_for_any_block_change_nothing(monkeypatch):
    origin = _net("thin_r20")
    fake = {}

    def plan_targets(model, batches, shape, kind_name, target, *a, **k):
        fake.update(model=model, target=target)
        return real(model, batches, shape, kind_name, target, *a, **k)

    real = alloc_walk.plan_targets
    monkeypatch.setattr(alloc_walk, "plan_targets", plan_targets)
    env0, entry0, _lines0, records0 = _plan(origin, {"SPECTRA_ALLOC_KIND": "uniform"})
    off = dict(fake)
    for flags, mode in (({"SPECTRA_DEPTH_BLOCKS": "[]"}, "blocks"), ({"SPECTRA_DEPTH_SHARE": "0.05"}, "share")):
        env, entry, lines, records = _plan(origin, {"SPECTRA_ALLOC_KIND": "uniform", **flags})
        assert fake["target"] == off["target"] == TARGET - 0.02 and fake["model"] is env.current_model
        assert alloc_walk.state_digest(env.current_model) == alloc_walk.state_digest(origin)
        assert entry["widths"] == entry0["widths"] and entry["depth"]["blocks"] == [] and entry["depth"]["mode"] == mode
        planned = _record(records, "alloc_plan")
        assert {k: v for k, v in planned.items() if k != "depth"} == _record(records0, "alloc_plan")
        assert planned["depth"]["kept"] == 1.0 and planned["depth"]["target"] == TARGET - 0.02
        assert "removed 0: []" in next(line for line in lines if line.startswith("[alloc] depth "))


def test_a_reset_that_reloads_the_origin_gets_the_blocks_removed_again():
    origin = _net("thin_r20")
    blocks = ["layer1.2", "layer3.1"]
    env, entry, _lines, _records = _plan(origin, {"SPECTRA_ALLOC_KIND": "uniform", "SPECTRA_DEPTH_BLOCKS": json.dumps(blocks)})
    reduced = env.current_model
    assert all(isinstance(reduced.get_submodule(n), nn.Identity) for n in blocks)
    with _cell({"SPECTRA_ALLOC_KIND": "uniform", "SPECTRA_DEPTH_BLOCKS": json.dumps(blocks)}):
        assert alloc_walk._state(env) is entry and env.current_model is reduced   # nothing to do: the same network
        env.current_model = copy.deepcopy(origin)                          # what ``reset`` does for the next episode
        env._ratio_cache = {"flops_ratio": 1.0}
        env.original_flops = None
        assert alloc_walk._state(env) is entry
    assert all(isinstance(env.current_model.get_submodule(n), nn.Identity) for n in blocks)
    assert alloc_walk.state_digest(env.current_model) == alloc_walk.state_digest(reduced)
    assert env.original_flops == entry["depth"]["flops0"]
    assert env.flops_ratio() == pytest.approx(entry["depth"]["kept"])      # the stale probe of the reloaded origin is gone


def test_an_agent_kind_plans_the_reduced_network_on_the_rescaled_budget_and_fresh_sensitivity_channels(monkeypatch):
    origin = _net("thin_r20")
    blocks, seen = ["layer2.1"], {}

    def plan_for_env(env, target, path, k_min, **kw):                      # the frozen agent, stood in for by a rule's plan
        seen.update(target=target, kw=kw, model=env.current_model, sens=env._layer_sens)
        widths, info = alloc_walk.plan_targets(env.current_model, None, SHAPE, "uniform", target, budget="flops", min_width=2)
        return widths, dict(info, kind="agent", policy="stand-in")

    monkeypatch.setattr(plan_agent, "plan_for_env", plan_for_env)
    layers0 = len(ModelWithRows(copy.deepcopy(origin)).all_layers)
    with _cell({"SPECTRA_ALLOC_KIND": "agent", "SPECTRA_PLAN_AGENT": "stand-in.pt", "SPECTRA_DEPTH_BLOCKS": json.dumps(blocks)}) \
            as (_mp, lines, records):
        env = _env(origin)
        env._layer_sens = torch.full((layers0, 2), 7.0)                    # reset's channels, measured on the origin
        entry = alloc_walk._state(env)
    left = entry["depth"]["kept"]
    assert seen["model"] is env.current_model and isinstance(seen["model"].get_submodule("layer2.1"), nn.Identity)
    assert seen["target"] == pytest.approx((TARGET - 0.02) / left) and seen["kw"] == {"budget": "flops", "kappa": TARGET / left}
    layers = len(ModelWithRows(env.current_model).all_layers)
    assert layers < layers0 and tuple(seen["sens"].shape) == (layers, 2) and not bool((seen["sens"] == 7.0).any())
    planned = _record(records, "alloc_plan")
    assert planned["kind"] == "agent" and planned["target"] == pytest.approx(TARGET - 0.02)
    assert 0.1 < planned["kept"] < 0.3 and planned["depth"]["blocks"] == blocks   # a share of the origin
    assert any(line.startswith(f"[alloc] tiny_r20w4.pt: agent stand-in plan keeps x{planned['kept']:.3f} of the FLOPs "
                               f"(target x0.180 = walk target − 0.02)") for line in lines)
