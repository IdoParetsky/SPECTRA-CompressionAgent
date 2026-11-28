"""
C2-RT (queue row C2-RT, 28 Nov 2026): the recovery-aligned training reward ``SPECTRA_PLAN_PROXY=pr<S>`` and what the
retrain needs around it. Every piece is behind a new default-off flag (the block in ``src/fortify.py`` lists them).

* (A) ``pr<S>`` (``plan_agent.NetInstance.probe_reward``): the grammar (the plan trainer takes it, every other reader of
  ``parse_proxy`` refuses it as before); the reward is the real cut after exactly S optimizer steps at a constant lr
  (by hand: SGD, momentum 0.9, weight decay 5e-4, the handler's clip), with no epoch end and no restore; the lr flag;
  the refusal of a warmup and of S above one epoch; every plan of an instance on the same batches and augmentations;
  the recipe line; the trainer's opening line, checkpoints and refusal of a chained job under another proxy or lr.
* Flags off: the trainer is the loop it was, to the bit (against tree_v41's loop on real rewards here; against an
  untouched reference tree in two processes when ``SPECTRA_C2_REF_TREE`` names one).
* (B) ``SPECTRA_SENS_BN_RECAL`` reaches every measurement the plan trainer makes (the states' sensitivity columns, the
  residual's prior, the menu's rules), and a policy trained with it is refused by an evaluation without it, and back.
* (C) the averaged weights (``SPECTRA_PLAN_EMA``) are planned with by naming their file: the head is rebuilt from the
  checkpoint, never from the evaluation's flags; ``SPECTRA_PLAN_AGENT_WEIGHTS`` refuses the other file.
* (D) the check script's reading of its TSV and its scoring calls (``scripts/_tmp_s28nov_c2_check.py``).

CPU only, no datasets.  python -m pytest tests/test_c2_probe_reward.py -v
"""

import contextlib
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.test_pruning import _init_static_conf  # noqa: E402

_init_static_conf()

from tests.test_plan_agent import LAYOUT, SHAPE, V10_FLAGS, _loader  # noqa: E402
from tests.test_plan_agent import _instance as _toy_instance  # noqa: E402
from tests.test_plan_menu import MENU, MENU_FLAG, RESIDUAL_META, T1, _origin, _save, _seed_all  # noqa: E402
from tests.test_v25_plan_resume import _equal, _prepare, _steps, _weights  # noqa: E402
from tests.test_v25_plan_resume import _run as _job  # noqa: E402
from tests.test_agent_v2 import (_DRIVER, _TREE_JOBS, MENU_LINE, SHARD, _clear, _go, _menu_instance,  # noqa: E402
                                 _run_v41, _same_folder, _timeless)
from src import alloc_walk, fortify, plan_agent, plan_proxies, plan_trainer, recovery_edits  # noqa: E402
from src.ModelHandlers.ClassificationHandler import ClassificationHandler  # noqa: E402
import src.group_sensitivity as group_sensitivity  # noqa: E402
import src.run_recorder as recorder  # noqa: E402
import src.utils as utils  # noqa: E402

FLAG_PREFIXES = ("SPECTRA_PLAN_", "SPECTRA_ALLOC_", "SPECTRA_FT_", "SPECTRA_EVAL_", "SPECTRA_FIXED_TARGET",
                 "SPECTRA_MIN_WIDTH", "SPECTRA_STEM_ROWS", "SPECTRA_SENS_BN_RECAL", "SPECTRA_PROBE_BATCHES",
                 "SPECTRA_FINETUNE_PATIENCE", "SPECTRA_AMP", "SPECTRA_CHANNELS_LAST", "SPECTRA_SKIP_FT_GC")
FROM_ENV = plan_agent.NetInstance.__dict__["from_env"]  # the real reader: the trainer jobs below replace it
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "_tmp_s28nov_c2_check.py"
HANDLER_RECIPE = ("optim=sgd lr={lr} cosine=1 schedule=cosine wd=0.0005 mixup=0 smooth=0 kd=0 patience=3 epochs=2 "
                  "select=last")
# the retrain's learner flags (queue row C2-RT, "hec_kp"), as a trainer job sets them
HEC_KP = {"SPECTRA_PLAN_MENU_BOUND": "4", "SPECTRA_PLAN_MENU_ENT": "0.05", "SPECTRA_PLAN_MENU_KAPPA": "bins",
          "SPECTRA_PLAN_SPLIT": "1", "SPECTRA_PLAN_EMA": "0.999", "SPECTRA_PLAN_LR_SCHEDULE": "cosine",
          "SPECTRA_PLAN_KAPPA_POINTS": "0.45,0.2:0.5:0.05", "SPECTRA_PLAN_MENU_LOG": "1"}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith(FLAG_PREFIXES):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(recorder, "record", lambda *a, **k: None)
    yield


@pytest.fixture
def v10_env(monkeypatch):
    for key, value in V10_FLAGS.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("SPECTRA_STATE_TOKENS", raising=False)


@pytest.fixture
def small_batch(monkeypatch):
    """The probe's batch at the toy loader's 16 (64 images: four steps to the epoch), so a step costs nothing."""
    monkeypatch.setattr(plan_agent, "PR_BATCH", 16)


@pytest.fixture
def optimizer_steps():
    """Every optimizer step taken anywhere, in order: (the optimizer's class, its lr / momentum / weight decay)."""
    # torch.optim deletes its submodules' names from its own namespace: the module is read by its full name
    register = getattr(importlib.import_module("torch.optim.optimizer"), "register_optimizer_step_post_hook", None)
    if register is None:
        pytest.skip("this torch has no global optimizer step hook")
    seen = []
    handle = register(lambda opt, args, kwargs: seen.append(
        (type(opt).__name__, {key: opt.param_groups[0].get(key) for key in ("lr", "momentum", "weight_decay",
                                                                             "nesterov")})))
    yield seen
    handle.remove()


# ------------------------------------------------------------------ helpers


def _recipe(steps, per_epoch, batch=16, lr="0.01", loader="DataLoader", aug="none", extra=""):
    """The reward's recipe line, as ``NetInstance.recipe_line`` keeps it."""
    return (f"pr{steps}: steps={steps} lr={lr} (constant: the first {steps} of the {per_epoch} steps of epoch 1 of 2; "
            f"the cosine steps per epoch, no warmup) batch={batch} momentum=0.9 wd=0.0005 mixup=0 smooth=0 kd=0 "
            f"loader={loader} aug={aug}{extra} | handler: " + HANDLER_RECIPE.format(lr=lr))


def _plan_widths(inst, kappa=0.6, slope=0.1):
    widths, _info = plan_agent.decode([slope * k for k in range(inst.n_groups)], inst.pm, kappa)
    return widths


def _rng_state():
    """The global torch / random / numpy state as plain Python values (comparable with ``==``)."""
    npy = np.random.get_state()
    return torch.get_rng_state().tolist(), random.getstate(), (npy[0], npy[1].tolist(), tuple(npy[2:]))


class _Watched(ClassificationHandler):
    """The stock handler; ``returned`` says its ``train_model`` came back on its own (an epoch ended)."""

    returned = False

    def train_model(self, *args, **kwargs):
        out = super().train_model(*args, **kwargs)
        type(self).returned = True
        return out


def _handler(model):
    return _Watched(model, nn.CrossEntropyLoss())


def _by_hand(inst, widths, batches, lr=0.01):
    """The object itself, without the handler: the real cut, then one SGD step per batch at ``lr`` (momentum 0.9,
    weight decay 5e-4, cross-entropy, the gradient clipped at norm 1), in train mode."""
    real = alloc_walk.cut_to(inst.model, inst.plan, plan_agent.rates_of(widths, inst.pm.widths0), SHAPE)
    for param in real.parameters():
        param.requires_grad = True
    real.train()
    optimizer = torch.optim.SGD(real.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    for x, y in batches:
        optimizer.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(real(x), y).backward()
        torch.nn.utils.clip_grad_norm_(list(real.parameters()), max_norm=1.0)
        optimizer.step()
    return real


def _spy_hook(monkeypatch):
    """Every ``ProbeHook.on_step`` call: (the step, the lr the handler reports after it, its loss)."""
    seen, real = [], plan_agent.ProbeHook.on_step

    def on_step(self, step, loss, grad_norm, lr):
        seen.append((int(step), float(lr), float(loss)))
        return real(self, step, loss, grad_norm, lr)

    monkeypatch.setattr(plan_agent.ProbeHook, "on_step", on_step)
    return seen


class _Noisy(torch.utils.data.Dataset):
    """64 fixed images, each read with fresh noise from the global generator: a stand-in for a crop and a flip."""

    def __init__(self, n=64, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.x, self.y = torch.randn(n, *SHAPE, generator=g), torch.randint(0, 10, (n,), generator=g)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return self.x[index] + 0.1 * torch.randn(SHAPE), self.y[index]


class _Fake:
    """A handler that trains nothing and drives the reward's hook as scripted (``steps`` calls at ``lr``)."""

    recipe = "Fine-tune recipe: " + HANDLER_RECIPE.format(lr="0.01") + " trainable=10"
    steps, lr, loss, end = None, 0.01, 0.25, False

    def __init__(self, net):
        pass

    def train_model(self, loader, step_hook=None, **kwargs):
        if self.recipe:
            utils.print_flush(self.recipe)
        step_hook.on_start(None)
        for step in range(1, (len(loader) if self.steps is None else self.steps) + 1):
            step_hook.on_step(step, torch.tensor(self.loss), torch.tensor(1.0), self.lr)
        step_hook.on_end(0)


def _fake(**settings):
    return type("Fake", (_Fake,), settings)


# ------------------------------------------------------------------ (A) the grammar and the flags


def test_the_trainers_grammar_takes_pr_and_every_other_reader_refuses_it(monkeypatch):
    assert plan_agent.parse_proxy("pr125", pr=True) == ("pr", 125)
    assert plan_agent.parse_proxy(" PR5 ", ce=True, pr=True) == ("pr", 5)
    for bad in ("pr", "pr0", "prx", "pr-1", "pr1.5", "pr5x2", "pr 5", "pr5_2", "p5", "probe5", "125"):
        with pytest.raises(ValueError, match="expected cut, bn<N>, fs<S> or ft<E>"):
            plan_agent.parse_proxy(bad, ce=True, pr=True)
    # the names of before, as before
    assert [plan_agent.parse_proxy(name, ce=True, pr=True) for name in ("cut", "bn8", "fs16", "ft2", "cutce", "bnce4")] \
        == [("cut", 0), ("bn", 8), ("fs", 16), ("ft", 2), ("cutce", 0), ("bnce", 4)]
    assert plan_agent.parse_proxy("bn8", pr=True) == ("bn", 8) == plan_agent.parse_proxy("bn8")
    assert plan_agent.PROXIES == ("cut", "bn", "fs", "ft")
    with pytest.raises(ValueError):
        plan_agent.parse_proxy("cutce", pr=True)                       # pr opens pr<S> alone
    # every other reader: the default call, the cross-entropy switch alone, the judge's grammar (with or without pr)
    for kwargs in ({}, {"ce": True}):
        with pytest.raises(ValueError, match="expected cut, bn<N>, fs<S> or ft<E>"):
            plan_agent.parse_proxy("pr125", **kwargs)
    for kwargs in ({"judge": True}, {"judge": True, "pr": True}, {"judge": True, "ce": True, "pr": True}):
        with pytest.raises(ValueError, match="rc<E>"):
            plan_agent.parse_proxy("pr125", **kwargs)
    # ... and the readers themselves: the random search, the safety net's judge, AMC's search, the eval's proxies
    monkeypatch.setenv("SPECTRA_ALLOC_RANDBEST_PROXY", "pr125")
    with pytest.raises(ValueError, match="plan reward proxy 'pr125'"):
        alloc_walk.randbest_proxy()
    monkeypatch.setenv("SPECTRA_ALLOC_FALLBACK_PROXY", "ft1,pr125")
    with pytest.raises(ValueError, match="plan reward proxy 'pr125'"):
        alloc_walk.fallback_proxies()
    from src import amc_search
    monkeypatch.setenv("SPECTRA_ALLOC_AMC_PROXY", "pr125")
    with pytest.raises(ValueError, match="plan reward proxy 'pr125'"):
        amc_search.proxy()
    monkeypatch.setenv("SPECTRA_EVAL_PROXIES", "cut,pr125")
    with pytest.raises(ValueError, match="unknown proxy 'pr125'"):
        plan_proxies.proxies()
    inst = _toy_instance()
    scorer = plan_proxies.PlanScorer(inst.model, inst.plan, _loader(seed=1, shuffle=False), "cpu",
                                     train_loader=inst.train_loader, input_shape=SHAPE)
    with pytest.raises(ValueError, match="plan reward proxy 'pr125'"):
        scorer.batches("pr125", 0)
    with pytest.raises(ValueError, match="plan reward proxy 'pr125'"):
        scorer.score(_plan_widths(inst), "pr125", 0)
    # the trainer's own config takes it
    assert plan_trainer.config().proxy == "bn32"
    monkeypatch.setenv("SPECTRA_PLAN_PROXY", "pr125")
    assert plan_trainer.config().proxy == "pr125"
    for bad in ("pr0", "pr", "pr1.5"):
        monkeypatch.setenv("SPECTRA_PLAN_PROXY", bad)
        with pytest.raises(ValueError):
            plan_trainer.config()


def test_the_new_flags_are_off_by_default_and_parse_strictly(monkeypatch):
    assert fortify.plan_pr_lr() == 0.01 and fortify.plan_pr_graph() is False and fortify.plan_agent_weights() is None
    assert (plan_agent.PR_BATCH, plan_agent.PR_MOMENTUM, plan_agent.PR_WD, plan_agent.PR_EPOCHS) == (256, 0.9, 5e-4, 2)
    for raw, want in (("0.02", 0.02), (" 1e-3 ", 0.001), ("0.1", 0.1)):
        monkeypatch.setenv("SPECTRA_PLAN_PR_LR", raw)
        assert fortify.plan_pr_lr() == want
    for bad in ("0", "-0.01", "nan", "inf", "fast", "0,01"):
        monkeypatch.setenv("SPECTRA_PLAN_PR_LR", bad)
        with pytest.raises(ValueError, match="SPECTRA_PLAN_PR_LR"):
            fortify.plan_pr_lr()
    monkeypatch.delenv("SPECTRA_PLAN_PR_LR")
    for raw, want in (("1", True), ("0", False), ("on", True)):
        monkeypatch.setenv("SPECTRA_PLAN_PR_GRAPH", raw)
        assert fortify.plan_pr_graph() is want
    monkeypatch.delenv("SPECTRA_PLAN_PR_GRAPH")
    for raw, want in (("ema", "ema"), (" EMA ", "ema"), ("last", "last")):
        monkeypatch.setenv("SPECTRA_PLAN_AGENT_WEIGHTS", raw)
        assert fortify.plan_agent_weights() == want
    for bad in ("avg", "1", "both", "ema,last"):
        monkeypatch.setenv("SPECTRA_PLAN_AGENT_WEIGHTS", bad)
        with pytest.raises(ValueError, match="SPECTRA_PLAN_AGENT_WEIGHTS"):
            fortify.plan_agent_weights()
    monkeypatch.delenv("SPECTRA_PLAN_AGENT_WEIGHTS")
    # what the trainer names and writes: nothing without the proxy; the lr with it, whether or not its flag is set
    assert plan_trainer.av2_settings(plan_trainer.config()) == {}
    assert plan_trainer.AV2_ORDER[-3:] == ("pr_steps", "pr_lr", "pr_graph")
    monkeypatch.setenv("SPECTRA_PLAN_PROXY", "pr3")
    cfg = plan_trainer.config()
    assert plan_trainer.av2_settings(cfg) == {"pr_steps": 3, "pr_lr": 0.01}
    assert plan_trainer.av2_line({"pr_steps": 3, "pr_lr": 0.01}) == " | av2: pr_steps=3 pr_lr=0.01"
    assert plan_trainer.av2_meta({"pr_steps": 3, "pr_lr": 0.01}) == {"pr_steps": 3, "pr_lr": 0.01}
    monkeypatch.setenv("SPECTRA_PLAN_PR_LR", "0.02")
    monkeypatch.setenv("SPECTRA_PLAN_PR_GRAPH", "1")
    monkeypatch.setenv("SPECTRA_PLAN_EMA", "0.9")
    av2 = plan_trainer.av2_settings(cfg)
    assert av2 == {"ema": 0.9, "pr_steps": 3, "pr_lr": 0.02, "pr_graph": True}
    assert plan_trainer.av2_line(av2) == " | av2: ema=0.9 pr_steps=3 pr_lr=0.02 pr_graph=1"
    assert plan_trainer.av2_meta(av2) == {"ema": 0.9, "pr_steps": 3, "pr_lr": 0.02}   # the graphs are speed only


def test_pr_flags_beside_another_proxy_and_a_bad_lr_are_refused_before_any_origin_is_read(monkeypatch, v10_env):
    monkeypatch.setattr(plan_agent.NetInstance, "from_env",
                        classmethod(lambda cls, *a, **k: pytest.fail("refused before the origins are read")))
    monkeypatch.setattr(utils, "print_flush", lambda *a, **k: None)
    monkeypatch.setenv("SPECTRA_PLAN_NETS", "toy")
    for proxy in ("cut", "bn2", "fs2", "ft1", "cutce"):
        monkeypatch.setenv("SPECTRA_PLAN_PROXY", proxy)
        for flag, value in (("PR_LR", "0.01"), ("PR_GRAPH", "1")):
            monkeypatch.setenv(f"SPECTRA_PLAN_{flag}", value)
            with pytest.raises(ValueError, match=f"SPECTRA_PLAN_{flag} belongs to the pr<S> proxy; "
                                                 f"SPECTRA_PLAN_PROXY={proxy}"):
                plan_trainer.run(None, SHARD)
            monkeypatch.delenv(f"SPECTRA_PLAN_{flag}")
    monkeypatch.setenv("SPECTRA_PLAN_PROXY", "pr3")
    monkeypatch.setenv("SPECTRA_PLAN_PR_LR", "0")
    with pytest.raises(ValueError, match="SPECTRA_PLAN_PR_LR='0': expected a finite number above 0"):
        plan_trainer.run(None, SHARD)
    monkeypatch.delenv("SPECTRA_PLAN_PR_LR")
    monkeypatch.setenv("SPECTRA_PLAN_FS_GUARD", "1")
    with pytest.raises(ValueError, match="SPECTRA_PLAN_FS_GUARD watches the fs<S> proxy's fine-tune; "
                                         "SPECTRA_PLAN_PROXY=pr3"):
        plan_trainer.run(None, SHARD)


# ------------------------------------------------------------------ (A) the batches


def test_batches_for_pr_are_the_first_s_batches_of_the_probes_loader_under_the_seed(small_batch):
    inst = _toy_instance()
    assert inst._probe is None
    loader, aug = inst.probe_loader()
    assert loader is inst.train_loader and aug == "none" and inst.probe_loader() is inst._probe   # built once
    b = inst.batches("pr3", 5)
    assert isinstance(b, plan_agent.ProbeBatches) and len(b) == 3 and (b.seed, b.per_epoch) == (5, 4)
    assert all(x.shape == (16, *SHAPE) and y.shape == (16,) and y.dtype == torch.long for x, y in b)
    again, other = inst.batches("pr3", 5), inst.batches("pr3", 6)
    assert all(torch.equal(x, x2) and torch.equal(y, y2) for (x, y), (x2, y2) in zip(b, again))
    assert not torch.equal(b[0][0], other[0][0])
    plain = plan_agent.ft_batches(inst.train_loader, 3, 5, "cpu")           # the fs<S> draw of the same loader
    assert all(torch.equal(x, x2) and torch.equal(y, y2) for (x, y), (x2, y2) in zip(b, plain))
    whole = inst.batches("pr4", 5)                                          # S = one epoch: every image once
    everything = torch.cat([y for _x, y in inst.train_loader])
    assert sorted(torch.cat([y for _x, y in whole]).tolist()) == sorted(everything.tolist())
    assert all(torch.equal(x, x2) for (x, _y), (x2, _y2) in zip(b, whole))  # a longer S extends a shorter one
    _seed_all(3)
    before = _rng_state()
    inst.batches("pr4", 9)
    assert _rng_state() == before                                           # the draw puts every generator back
    with pytest.raises(ValueError, match=r"toy\.pt: pr5 asks for 5 SGD steps, but one epoch of its loader has 4 at "
                                         r"batch 16; .* use S <= 4"):
        inst.batches("pr5", 5)
    assert inst.probe_steps(4) == 4 == inst.probe_steps(1)
    with pytest.raises(ValueError, match="use S <= 4"):
        inst.probe_steps(5)
    # the other proxies' batches are what they were
    assert inst.batches("ft1", 7) == 7 and inst.batches("cut", 7) == [] and len(inst.batches("bn2", 7)) == 2
    assert not isinstance(inst.batches("fs2", 7), plan_agent.ProbeBatches)


def test_the_probes_loader_is_the_final_recoverys_at_batch_256_and_the_recipe_line_names_it():
    inst = _toy_instance()
    inst.train_loader = _loader(n=600, batch=64)                            # the walk's batch is not the probe's
    loader, aug = inst.probe_loader()
    made, made_aug = utils.final_ft_train_loader(inst.train_loader, 256)    # the runner's own call for the final recovery
    assert loader is not inst.train_loader and loader.batch_size == 256 == made.batch_size and aug == made_aug == "none"
    assert loader.dataset is inst.train_loader.dataset and len(loader) == 3 == inst.probe_steps(3)
    with pytest.raises(ValueError, match="pr4 asks for 4 SGD steps, but one epoch of its loader has 3 at batch 256"):
        inst.batches("pr4", 1)
    batches = inst.batches("pr2", 7)
    assert [tuple(x.shape) for x, _y in batches] == [(256, *SHAPE)] * 2 and batches.per_epoch == 3
    widths = _plan_widths(inst)
    r = inst.reward(widths, "pr2", batches)
    assert math.isfinite(r)
    assert r == pytest.approx(100.0 * (plan_agent.accuracy(_by_hand(inst, widths, batches), inst.val) - inst.origin_val))
    assert inst.recipe_line == _recipe(2, 3, batch=256)
    for token in (" steps=2 ", " lr=0.01 ", " batch=256 ", " momentum=0.9 ", " wd=0.0005 ", " loader=DataLoader ",
                  " aug=none "):
        assert token in f" {inst.recipe_line} "
    # a loader that cannot be put at the probe's batch is refused
    inst._probe = None
    inst.train_loader = types.SimpleNamespace(batch_size=256)
    real = utils.final_ft_train_loader
    try:
        utils.final_ft_train_loader = lambda train_loader, batch: (types.SimpleNamespace(batch_size=128), "none")
        with pytest.raises(RuntimeError, match="the pr<S> reward's loader has batch 128, not 256"):
            inst.probe_loader()
    finally:
        utils.final_ft_train_loader = real


# ------------------------------------------------------------------ (A) the reward


def test_pr_reward_is_the_real_cut_after_exactly_s_steps_at_a_constant_lr(monkeypatch, small_batch, optimizer_steps):
    inst = _toy_instance()
    seen = []

    def create(net):
        seen.append(net)
        return _handler(net)

    inst.create_handler = create
    _Watched.returned = False
    origin = {key: value.clone() for key, value in inst.model.state_dict().items()}
    widths = _plan_widths(inst)
    batches = inst.batches("pr3", 5)
    kept = [(x.clone(), y.clone()) for x, y in batches]
    reported = _spy_hook(monkeypatch)
    schedule_steps = []
    real_step = torch.optim.lr_scheduler.LRScheduler.step
    monkeypatch.setattr(torch.optim.lr_scheduler.LRScheduler, "step",
                        lambda self, *a, **k: schedule_steps.append(type(self).__name__) or real_step(self, *a, **k))
    # a job's own recipe keys and the evaluation's final-recovery keys: the reward hides every one, and puts them back
    job = {"SPECTRA_FT_OPTIM": "adam", "SPECTRA_FT_SGD_LR": "0.5", "SPECTRA_FT_MOMENTUM": "0", "SPECTRA_FT_WD": "0.1",
           "SPECTRA_FT_COSINE": "0", "SPECTRA_FT_SCHEDULE": "warmcos", "SPECTRA_FT_WARMUP_EPOCHS": "1",
           "SPECTRA_FT_MIXUP": "0.4", "SPECTRA_FT_LABEL_SMOOTH": "0.1", "SPECTRA_FT_KD": "1",
           "SPECTRA_EVAL_FINAL_FT_SCHEDULE": "warmcos", "SPECTRA_EVAL_FINAL_FT_LR": "0.1",
           "SPECTRA_EVAL_FINAL_FT_BATCH": "128", "SPECTRA_EVAL_FINAL_FT_CUDA_GRAPH": "1"}
    for key, value in job.items():
        monkeypatch.setenv(key, value)
    _seed_all(11)
    before, printer = _rng_state(), utils.print_flush
    del optimizer_steps[:]
    r = inst.reward(widths, "pr3", batches)
    taken = list(optimizer_steps)
    assert _rng_state() == before and utils.print_flush is printer          # every generator and the log, put back
    assert {key: os.environ.get(key) for key in job} == job
    assert isinstance(r, float) and math.isfinite(r)
    # exactly three optimizer steps, each at lr 0.01, momentum 0.9 and weight decay 5e-4; the lr never moved
    assert taken == [("SGD", {"lr": 0.01, "momentum": 0.9, "weight_decay": 5e-4, "nesterov": False})] * 3
    assert [(step, lr) for step, lr, _loss in reported] == [(1, 0.01), (2, 0.01), (3, 0.01)]
    assert all(math.isfinite(loss) for _s, _lr, loss in reported)
    # no epoch ended: the schedule stepped once, when it was built, and the handler was stopped inside its loop
    assert schedule_steps == ["CosineAnnealingLR"] and _Watched.returned is False
    # a structural cut to the plan's widths, every parameter trainable; the origin and the batches are untouched
    assert len(seen) == 1 and seen[0] is not inst.cutter.work and seen[0] is not inst.model
    assert alloc_walk.group_widths(seen[0], inst.pm.rows) == widths
    assert utils.calc_num_parameters(seen[0]) == inst.pm.params(widths) < inst.pm.total0
    assert all(p.requires_grad for p in seen[0].parameters())
    for key, value in inst.model.state_dict().items():
        assert torch.equal(value, origin[key]), key
    assert all(torch.equal(x, x0) and torch.equal(y, y0) for (x, y), (x0, y0) in zip(batches, kept))
    # the same network by hand: three SGD steps on the same batches, and the val half read in eval mode
    expect = _by_hand(inst, widths, kept)
    assert r == pytest.approx(100.0 * (plan_agent.accuracy(expect, inst.val) - inst.origin_val))
    state = seen[0].state_dict()
    for key, value in state.items():
        torch.testing.assert_close(value, expect.state_dict()[key], atol=1e-6, rtol=1e-6)
    tracked = [int(value) for key, value in state.items() if key.endswith("num_batches_tracked")]
    assert tracked and set(tracked) == {3}                                   # three train-mode forwards, no more
    # one step fewer, or one more, is another network: the count is exact
    for other in (kept[:2], kept + kept[:1]):
        off = _by_hand(inst, widths, other).state_dict()
        assert any(not torch.allclose(value, off[key], atol=1e-6, rtol=1e-6) for key, value in state.items()
                   if value.dtype.is_floating_point)
    assert inst.recipe_line == _recipe(3, 4)
    # the same plan on the same batches reads the same; the unit is finetune_reward's (points against the origin's val)
    assert inst.reward(dict(widths), "pr3", batches) == r
    whole = inst.reward(dict(inst.pm.widths0), "pr3", batches)              # the uncut net, recovered three steps
    assert whole == pytest.approx(100.0 * (plan_agent.accuracy(_by_hand(inst, dict(inst.pm.widths0), kept), inst.val)
                                           - inst.origin_val))


def test_pr_lr_flag_sets_the_constant_lr_and_a_warmup_is_refused(monkeypatch, small_batch, optimizer_steps):
    inst = _toy_instance()
    inst.create_handler = _handler
    widths = _plan_widths(inst)
    batches = inst.batches("pr2", 3)
    reported = _spy_hook(monkeypatch)
    monkeypatch.setenv("SPECTRA_PLAN_PR_LR", "0.05")
    del optimizer_steps[:]
    r = inst.reward(widths, "pr2", batches)
    assert [lr for _step, lr, _loss in reported] == [0.05, 0.05]
    assert [step[1]["lr"] for step in optimizer_steps] == [0.05, 0.05]
    assert r == pytest.approx(100.0 * (plan_agent.accuracy(_by_hand(inst, widths, batches, lr=0.05), inst.val)
                                       - inst.origin_val))
    assert inst.recipe_line == _recipe(2, 4, lr="0.05")
    # a warmup: the handler's own per-batch schedule starts below the lr, and the hook refuses it before any step
    real = plan_proxies.probe_recipe

    @contextlib.contextmanager
    def warm(lr):
        with real(lr) as recipe:
            os.environ["SPECTRA_FT_SCHEDULE"] = "warmcos"                   # the recipe's own key: put back by it
            yield recipe

    monkeypatch.setenv("SPECTRA_FT_WARMUP_EPOCHS", "1")
    monkeypatch.setattr(plan_proxies, "probe_recipe", warm)
    _seed_all(4)
    before, printer = _rng_state(), utils.print_flush
    del optimizer_steps[:]
    with pytest.raises(RuntimeError, match=r"the pr2 recovery's learning rate is 0\.025 before step 1, not the "
                                           r"constant 0\.05 \(a warmup or a per-step schedule is on\)"):
        inst.reward(widths, "pr2", batches)
    assert optimizer_steps == [] and _rng_state() == before and utils.print_flush is printer
    assert "SPECTRA_FT_SCHEDULE" not in os.environ
    # a schedule that moves after a step is refused there (a longer warmup: the lr after step 1 is not the constant's)
    monkeypatch.setattr(plan_agent, "ProbeHook", type("NoStart", (plan_agent.ProbeHook,), {
        "on_start": lambda self, model: None}))
    longer = inst.batches("pr4", 3)
    with pytest.raises(RuntimeError, match=r"the pr4 recovery's learning rate is 0\.025 after step 1, not the "
                                           r"constant 0\.05"):
        inst.reward(widths, "pr4", longer)


def test_every_plan_of_an_instance_recovers_on_the_same_batches_and_augmentations(monkeypatch, tmp_path, v10_env,
                                                                                  small_batch):
    inst = _toy_instance()
    inst.train_loader = torch.utils.data.DataLoader(_Noisy(), batch_size=16, shuffle=True)
    # two passes over the loader differ in their order and in every image's augmentation ...
    first, second = [[x.clone() for x, _y in inst.train_loader] for _ in range(2)]
    assert not any(torch.equal(a, b) for a, b in zip(first, second))
    # ... the instance's batches are drawn once, and each of its plans recovers on exactly these
    batches = inst.batches("pr3", 5)
    fed = []

    def create(net):
        inputs = []
        fed.append(inputs)
        net.register_forward_pre_hook(lambda module, args: inputs.append((module.training, args[0].detach().clone())))
        return _handler(net)

    inst.create_handler = create
    w1, w2 = _plan_widths(inst), _plan_widths(inst, slope=-0.1)
    assert w1 != w2
    r1, r2, r1b = inst.reward(w1, "pr3", batches), inst.reward(w2, "pr3", batches), inst.reward(dict(w1), "pr3", batches)
    assert r1 == r1b and math.isfinite(r2)
    train = [[x for training, x in inputs if training] for inputs in fed]
    assert [len(inputs) for inputs in train] == [3, 3, 3]                   # S train-mode forwards per plan, no more
    assert torch.equal(train[0][0], train[1][0])                            # two plans: the same first batch ...
    assert all(torch.equal(a, b) for a, b in zip(train[0], train[1]))       # ... and every batch after it,
    assert all(torch.equal(a, x) for a, (x, _y) in zip(train[0], batches))  # the instance's own, images and noise
    assert all(not training for inputs in fed for training, _x in inputs[3:])   # then the val read, in eval mode
    assert sum(x.shape[0] for _t, x in fed[0][3:]) == sum(int(y.numel()) for _x, y in inst.val)
    again, other = inst.batches("pr3", 5), inst.batches("pr3", 6)
    assert all(torch.equal(x, x2) for (x, _y), (x2, _y2) in zip(batches, again))        # the seed, the same draw
    assert not torch.equal(batches[0][0], other[0][0])                      # another instance: another draw
    # in the trainer: one draw per instance, handed to its K plans, its mean plan and its references alike
    inst.create_handler = _handler
    calls, real_batches, real_reward = [], inst.batches, inst.reward

    def batches_spy(proxy, seed):
        out = real_batches(proxy, seed)
        calls.append(("batches", seed, out))
        return out

    def reward_spy(widths, proxy, drawn):
        if isinstance(drawn, plan_agent.ProbeBatches):
            calls.append(("reward", None, drawn))
        return real_reward(widths, proxy, drawn)

    inst.batches, inst.reward = batches_spy, reward_spy
    _prepare(monkeypatch, tmp_path, inst, SPECTRA_PLAN_PROXY="pr2", SPECTRA_PLAN_INSTANCES="2", SPECTRA_PLAN_K="3",
             SPECTRA_PLAN_REF_EVERY="1", SPECTRA_PLAN_SEED="7")
    plan_trainer.run(None, SHARD)
    draws = [k for k, call in enumerate(calls) if call[0] == "batches"]
    assert [calls[k][1] for k in draws] == [7 * 100003, 7 * 100003 + 1, 7]  # two instances, then the summary's
    for k, end in zip(draws, draws[1:] + [len(calls)]):
        rewards = calls[k + 1:end]
        assert len(rewards) == (7 if k != draws[-1] else 4)                 # K plans + the mean plan + three references
        assert all(call[2] is calls[k][2] for call in rewards)              # one object: the same S batches for all


def test_a_recovery_that_did_not_run_its_steps_or_ran_another_recipe_is_an_error(monkeypatch, small_batch):
    inst = _toy_instance()
    widths = _plan_widths(inst)
    batches = inst.batches("pr3", 1)
    printer = utils.print_flush
    for bad, text in (([], "list"), (None, "NoneType"), (5, "int"), (inst.batches("fs3", 1), "list"),
                      (inst.batches("pr2", 1), "2 of them")):
        with pytest.raises(ValueError, match=f"the pr3 reward takes the 3 batches batches\\(\\) returns for it, not "
                                             f"{text}"):
            inst.reward(widths, "pr3", bad)
    inst.create_handler = _fake(steps=2)                                    # the loop ended a step short
    with pytest.raises(RuntimeError, match=r"toy\.pt: the pr3 recovery did not run its 3 steps \(it ran 2\)"):
        inst.reward(widths, "pr3", batches)
    inst.create_handler = _fake(recipe="")                                  # no recipe line: not the handler's fine-tune
    with pytest.raises(RuntimeError, match="did not run its 3 steps"):
        inst.reward(widths, "pr3", batches)

    class Silent:
        def __init__(self, net):
            pass

        def train_model(self, *a, **k):
            return None

    inst.create_handler = Silent
    with pytest.raises(RuntimeError, match=r"did not run its 3 steps \(it ran 0\)"):
        inst.reward(widths, "pr3", batches)
    inst.create_handler = _handler                                          # batches of one image: the handler skips them
    with pytest.raises(RuntimeError, match=r"did not run its 3 steps \(it ran 0\)"):
        inst.reward(widths, "pr3", plan_agent.ProbeBatches([(x[:1], y[:1]) for x, y in batches], 1, 4))
    inst.create_handler = _fake(recipe="Fine-tune recipe: optim=adam lr=0.001 cosine=0 schedule=plateau wd=0 mixup=0.4 "
                                       "smooth=0 kd=1 patience=3 epochs=2 select=last trainable=10")
    with pytest.raises(RuntimeError, match=r"ran another recipe than the probe's: optim=adam \(not sgd\), lr=0\.001 "
                                           r"\(not 0\.01\), cosine=0 \(not 1\), schedule=plateau \(not cosine\), wd=0 "
                                           r"\(not 0\.0005\), mixup=0\.4 \(not 0\), kd=1 \(not 0\)"):
        inst.reward(widths, "pr3", batches)
    inst.create_handler = _fake(lr=0.02)                                    # the handler reports another lr
    with pytest.raises(RuntimeError, match=r"learning rate is 0\.02 after step 1, not the constant 0\.01"):
        inst.reward(widths, "pr3", batches)
    assert utils.print_flush is printer and inst.recipe_line is None

    class Wrong(ClassificationHandler):                                     # the stock handler under other settings
        def train_model(self, *a, **k):
            os.environ["SPECTRA_FT_MOMENTUM"] = "0.5"
            return super().train_model(*a, **k)

    inst.create_handler = lambda net: Wrong(net, nn.CrossEntropyLoss())
    with pytest.raises(RuntimeError, match=r"another recipe than the probe's: the optimizer's momentum=0\.5 \(not 0\.9\)"):
        inst.reward(widths, "pr3", batches)
    assert "SPECTRA_FT_MOMENTUM" not in os.environ
    # a loss that went NaN is flagged in the log; the reward still reads the net as it is
    shown = []
    monkeypatch.setattr(utils, "print_flush", lambda s, *a, **k: shown.append(str(s)))
    inst.create_handler = _fake(loss=float("nan"))
    assert math.isfinite(inst.reward(widths, "pr3", batches))
    assert len(shown) == 1 and "WARNING" in shown[0] and "pr3 recovery's loss went NaN or inf" in shown[0]
    assert inst.name in shown[0] and inst.recipe_line == _recipe(3, 4)
    del shown[:]
    inst.create_handler = _fake()
    assert math.isfinite(inst.reward(widths, "pr3", batches)) and shown == []  # the handler's lines stay captured


def test_pr_graph_asks_the_handler_for_cuda_graphs_and_runs_eager_without_a_gpu(monkeypatch, small_batch):
    inst = _toy_instance()
    widths = _plan_widths(inst)
    batches = inst.batches("pr2", 2)
    asked = []

    class Spy(ClassificationHandler):
        def train_model(self, *a, **k):
            asked.append(k.get("cuda_graph"))
            return super().train_model(*a, **k)

    inst.create_handler = lambda net: Spy(net, nn.CrossEntropyLoss())
    plain = inst.reward(widths, "pr2", batches)
    assert asked == [None] and inst.recipe_line == _recipe(2, 4)
    monkeypatch.setenv("SPECTRA_PLAN_PR_GRAPH", "1")
    graphed = inst.reward(widths, "pr2", batches)
    assert asked == [None, True]
    if not torch.cuda.is_available():                                       # no device: the handler runs eager, and says so
        assert graphed == plain and inst.recipe_line == _recipe(2, 4, extra=" graph=0")


# ------------------------------------------------------------------ (A) the trainer


def _pr_job(monkeypatch, folder, inst, **knobs):
    """One trainer job on the pr2 reward (K 2, batches of 2 instances): ``(lines, records)``."""
    return _job(monkeypatch, folder, inst, **{"SPECTRA_PLAN_PROXY": "pr2", "SPECTRA_PLAN_K": "2",
                                             "SPECTRA_PLAN_INSTANCES": "4", **knobs})


def test_trainer_runs_on_the_pr_reward_names_it_and_writes_it_to_the_checkpoints(monkeypatch, tmp_path, v10_env,
                                                                                 small_batch):
    inst = _toy_instance()
    inst.create_handler = _handler
    lines, records = _pr_job(monkeypatch, tmp_path, inst)
    head = [line for line in lines if line.startswith("[plan] trainer ")]
    assert len(head) == 1 and '"proxy": "pr2"' in head[0] and head[0].endswith(" | av2: pr_steps=2 pr_lr=0.01")
    assert "[plan] pr check: pr2 on 1 networks, 2 steps at lr 0.01 and batch 16; steps per epoch min 4 max 4; " \
           "loader aug none x1" in lines
    recipe = [line for line in lines if line.startswith("[plan] pr recipe ")]
    assert recipe == [f"[plan] pr recipe toy.pt: {_recipe(2, 4)}"] and inst.recipe_line == _recipe(2, 4)
    steps = [line for line in lines if line.startswith("[plan] it=")]
    assert len(steps) == 4 and lines.index(recipe[0]) < lines.index(steps[0])
    assert not any("Fine-tune recipe:" in line or "Epoch 1/" in line or "[plan] ft recipe" in line for line in lines)
    its = [r for r in records if "it" in r]
    assert len(its) == 4 and all(len(r["rewards"]) == 2 and all(math.isfinite(v) for v in r["rewards"]) for r in its)
    assert "mean_plan" in its[0] and set(its[2]["refs"]) == {"uniform", "sens", "inner"}
    assert len([r for r in records if "summary" in r]) == 1 and any(x.startswith("[plan] DONE 4 instances") for x in lines)
    # the rewards are the reward's own: the first instance's plans, scored again on the same seed's batches
    cfg = plan_trainer.config()
    first = inst.batches("pr2", cfg.seed * 100003)
    assert its[0]["refs"]["uniform"]["r"] == pytest.approx(
        inst.reward(inst.reference("uniform", its[0]["kappa"], cfg.k_min)[0], "pr2", first))
    for name in ("policy_latest.pt", "policy_it00004.pt"):
        blob = plan_agent.read_blob(str(tmp_path / name))
        assert (blob["proxy"], blob["pr_steps"], blob["pr_lr"]) == ("pr2", 2, 0.01)
        assert blob["recipe_line"] == _recipe(2, 4)
        assert blob["config"]["proxy"] == "pr2" and "pr_graph" not in blob and "fs_lr" not in blob
    # S above one epoch of a network's loader stops the run when that origin is read, before any instance
    _clear(monkeypatch)
    late = _prepare(monkeypatch, tmp_path / "late", inst, SPECTRA_PLAN_PROXY="pr5")
    with pytest.raises(ValueError, match="pr5 asks for 5 SGD steps, but one epoch of its loader has 4 at batch 16"):
        plan_trainer.run(None, SHARD)
    assert not any(line.startswith(("[plan] net ", "[plan] it=", "[plan] pr check")) for line in late)
    assert os.listdir(tmp_path / "late") == []


def test_a_chained_pr_job_is_the_uninterrupted_run_and_another_proxy_or_lr_is_refused(monkeypatch, tmp_path, v10_env,
                                                                                      small_batch):
    def job(name, **knobs):
        inst = _toy_instance()
        inst.create_handler = _handler
        _clear(monkeypatch)
        return _pr_job(monkeypatch, tmp_path / name, inst, SPECTRA_PLAN_STATE="1", **knobs)

    _lines, full = job("full")
    a_lines, a = job("a", SPECTRA_PLAN_MAX_MINUTES="1e-9")
    assert "[plan] MAX_MINUTES=1e-09 reached after 2 instances" in a_lines
    state = tmp_path / "a" / "trainer_state.pt"
    kept = plan_agent.read_blob(str(state))
    assert kept["done"] == 2 and kept["meta"]["proxy"] == "pr2"
    assert (kept["meta"]["pr_steps"], kept["meta"]["pr_lr"]) == (2, 0.01)
    assert kept["meta"]["recipe_line"] == _recipe(2, 4)
    b_lines, b = job("b", SPECTRA_PLAN_RESUME=str(state))
    assert f"[plan] resumed from {state} at 2 instances" in b_lines
    assert [line for line in b_lines if line.startswith("[plan] pr recipe ")] == [
        f"[plan] pr recipe toy.pt: {_recipe(2, 4)}"]                         # once per job, a resumed one too
    assert _steps(a) + _steps(b) == _steps(full)
    assert sum(abs(r["loss"]) > 1e-4 for r in _steps(full)) >= 2            # the comparison is not of zeros
    for name in ("policy_latest.pt", "policy_it00004.pt"):
        assert _equal(_weights(tmp_path / "b" / name), _weights(tmp_path / "full" / name)), name
        assert _equal({k: v for k, v in plan_agent.read_blob(str(tmp_path / "b" / name)).items() if k != "state_dict"},
                      {k: v for k, v in plan_agent.read_blob(str(tmp_path / "full" / name)).items()
                       if k != "state_dict"})
    # the CUDA graphs are speed only: a chained job may ask for them (eager here), and ends on the same weights
    g_lines, g = job("g", SPECTRA_PLAN_RESUME=str(state), SPECTRA_PLAN_PR_GRAPH="1")
    assert g_lines[0].endswith(" | av2: pr_steps=2 pr_lr=0.01 pr_graph=1")
    if not torch.cuda.is_available():
        assert _steps(g) == _steps(b)
        assert _equal(_weights(tmp_path / "g" / "policy_latest.pt"), _weights(tmp_path / "full" / "policy_latest.pt"))
        assert plan_agent.read_blob(str(tmp_path / "g" / "policy_latest.pt"))["recipe_line"] == _recipe(2, 4)
    # a chained job under another proxy, or another lr, is another run: refused, each difference named
    for change, text in (({"SPECTRA_PLAN_PROXY": "cut"},
                          r"pr_lr=0\.01 \(here None\); pr_steps=2 \(here None\); proxy='pr2' \(here 'cut'\)"),
                         ({"SPECTRA_PLAN_PROXY": "pr3"},
                          r"pr_steps=2 \(here 3\); proxy='pr2' \(here 'pr3'\); config\.proxy='pr2'"),
                         ({"SPECTRA_PLAN_PROXY": "ft1"}, r"proxy='pr2' \(here 'ft1'\)"),
                         ({"SPECTRA_PLAN_PR_LR": "0.02"}, r"pr_lr=0\.01 \(here 0\.02\)")):
        with pytest.raises(ValueError, match="SPECTRA_PLAN_RESUME=.*: the state's run had .*" + text):
            job("c", SPECTRA_PLAN_RESUME=str(state), **change)
    # and a state of another reward cannot feed a pr job
    other = tmp_path / "bn" / "trainer_state.pt"
    _clear(monkeypatch)
    _job(monkeypatch, tmp_path / "bn", _toy_instance(), SPECTRA_PLAN_STATE="1", SPECTRA_PLAN_MAX_MINUTES="1e-9")
    with pytest.raises(ValueError, match=r"pr_lr=None \(here 0\.01\); pr_steps=None \(here 2\); proxy='bn2' "
                                         r"\(here 'pr2'\)"):
        job("d", SPECTRA_PLAN_RESUME=str(other))


# ------------------------------------------------------------------ flags off: the loop it was, to the bit

IDENTITY = {
    "direct_bn2": {"SPECTRA_PLAN_STATE": "1"},
    "direct_fs2": {"SPECTRA_PLAN_PROXY": "fs2", "SPECTRA_PLAN_NORM_ADV": "0", "SPECTRA_PLAN_KAPPA": "0.25,0.85",
                   "SPECTRA_PLAN_STATE": "1"},
    "direct_ft1": {"SPECTRA_PLAN_PROXY": "ft1", "SPECTRA_PLAN_INSTANCES": "3", "SPECTRA_PLAN_K": "2",
                   "SPECTRA_PLAN_STATE": "1"},
    "direct_cutce": {"SPECTRA_PLAN_PROXY": "cutce", "SPECTRA_PLAN_INSTANCES": "3"},
}


@pytest.mark.parametrize("line", list(IDENTITY))
def test_with_another_proxy_the_trainer_is_the_loop_it_was_to_the_bit(monkeypatch, tmp_path, v10_env, line):
    """The direct line on the real rewards of before (the BatchNorm, masked fine-tune, handler fine-tune and
    cross-entropy proxies), once through tree_v41's loop and once through the trainer's: the same log lines, records,
    checkpoints and resumable state, bitwise. ``NetInstance.batches`` and ``reward`` are the changed ones on both sides,
    so a draw they added or moved shows against the reference tree (the test below), a statement the loop gained here."""
    out = {}
    for name, runner in (("v41", _run_v41), ("now", plan_trainer.run)):
        _clear(monkeypatch)
        inst = _toy_instance()
        lines = _prepare(monkeypatch, tmp_path / name, inst, **IDENTITY[line])
        assert not any(os.environ.get(f"SPECTRA_PLAN_{flag}") for flag in ("PR_LR", "PR_GRAPH"))
        runner(None, SHARD)
        out[name] = [_timeless(text, tmp_path / name) for text in lines]
        assert inst._probe is None                                          # the probe's loader was never built
    assert out["v41"] == out["now"]
    assert " | av2:" not in out["now"][0] and any(text.startswith("[plan] DONE ") for text in out["now"])
    assert not any(text.startswith("[plan] pr ") for text in out["now"])
    _same_folder(tmp_path / "v41", tmp_path / "now")
    blob = plan_agent.read_blob(str(tmp_path / "now" / "policy_latest.pt"))
    assert not {"pr_steps", "pr_lr", "pr_graph", "weights"} & set(blob)
    assert ("recipe_line" in blob) == (line == "direct_ft1")
    records = [json.loads(text) for text in open(tmp_path / "now" / "plan_train.jsonl", encoding="utf-8")]
    assert all(math.isfinite(v) for r in records if "it" in r for v in r["rewards"])


_C2_JOBS = _TREE_JOBS + [
    {"name": "direct_ft1", "env": {"SPECTRA_PLAN_PROXY": "ft1", "SPECTRA_PLAN_INSTANCES": "3", "SPECTRA_PLAN_K": "2",
                                   "SPECTRA_PLAN_STATE": "1"}},
    {"name": "direct_cutce", "env": {"SPECTRA_PLAN_PROXY": "cutce", "SPECTRA_PLAN_INSTANCES": "3"}},
]


@pytest.mark.skipif(not os.environ.get("SPECTRA_C2_REF_TREE"),
                    reason="set SPECTRA_C2_REF_TREE to a tree without C2-RT's code (tree_v42 with HEAD's trainer) to "
                           "compare this tree with it")
def test_flags_off_this_tree_and_the_reference_tree_write_the_same_bytes(tmp_path):
    """AGENT-V2's acceptance jobs (the direct line on the fs2 and bn2 proxies, the residual line, a mixed budget, the
    menu line, a menu run stopped and resumed, and one frozen-agent plan through ``plan_for_env``) and two more on the
    ft1 and cutce rewards, run from the reference tree and from this tree in two processes: every file is the same."""
    reference = os.path.realpath(os.environ["SPECTRA_C2_REF_TREE"])
    here = str(Path(__file__).resolve().parents[1])
    assert reference != os.path.realpath(here) and os.path.isfile(os.path.join(reference, "src", "plan_trainer.py"))
    with open(os.path.join(reference, "src", "plan_agent.py"), encoding="utf-8") as fh:
        assert "probe_reward" not in fh.read(), "the reference tree already holds C2-RT's code"
    driver = tmp_path / "driver.py"
    driver.write_text(_DRIVER, encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if not key.startswith("SPECTRA_")}
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"  # the reference tree is read, never written: no bytecode caches either
    for name, tree in (("ref", reference), ("new", here)):
        done = subprocess.run([sys.executable, str(driver), tree, str(tmp_path / name), json.dumps(_C2_JOBS)],
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                              timeout=2400)
        assert done.returncode == 0 and "DRIVER-DONE" in done.stdout, done.stdout[-3000:]
    for job in _C2_JOBS:
        folders = [tmp_path / name / job["name"] for name in ("ref", "new")]
        _same_folder(*folders, roots=(tmp_path / "ref", tmp_path / "new"))
        texts = [[_timeless(text, tmp_path / name) for text in
                  json.loads((tmp_path / name / (job["name"] + ".lines.json")).read_text(encoding="utf-8"))]
                 for name in ("ref", "new")]
        assert texts[0] == texts[1], job["name"]
        assert any(text.startswith("[plan] DONE ") for text in texts[1]) and " | av2:" not in texts[1][0]
    plans = [json.loads((tmp_path / name / "plan_for_env.json").read_text(encoding="utf-8")) for name in ("ref", "new")]
    for plan, name in zip(plans, ("ref", "new")):
        plan["lines"] = [_timeless(text, tmp_path / name) for text in plan["lines"]]
    assert plans[0] == plans[1]
    resumed = _weights(tmp_path / "new" / "menu_resume" / "policy_latest.pt")
    assert _equal(resumed, _weights(tmp_path / "new" / "menu" / "policy_latest.pt"))  # and the chain is the one run
    assert float(resumed["menu_head.weight"].abs().sum()) > 0                        # the comparison is not of zeros


# ------------------------------------------------------------------ (B) SPECTRA_SENS_BN_RECAL


def _count_recal(monkeypatch):
    """Every ``recovery_edits.recalibrate_batchnorm`` call (the measurement's own re-estimate), counted; it still runs."""
    calls, real = [], recovery_edits.recalibrate_batchnorm

    def counting(model, loader, device, n_batches=8):
        calls.append(int(n_batches))
        return real(model, loader, device, n_batches)

    monkeypatch.setattr(recovery_edits, "recalibrate_batchnorm", counting)
    return calls


def test_sens_bn_recal_reaches_every_measurement_the_plan_trainer_makes(monkeypatch, tmp_path, v10_env):
    monkeypatch.setattr(utils, "print_flush", lambda *a, **k: None)
    env, model, plan = _origin(monkeypatch)
    groups, keeps = len(plan), len(alloc_walk.curve_keeps())
    calls = _count_recal(monkeypatch)
    # flag off: nothing is re-estimated anywhere
    off = plan_agent.NetInstance.from_env(env, "toy.pt", None, None, zero=("sens",), with_cost=True, with_curves=True)
    assert calls == [] and group_sensitivity.sens_bn_recal() == 0
    # flag on. (1) the origin read: the sensitivities behind the residual's prior and the menu's sens / sens_cost
    # rules (one base read and one per group), then the damage curves behind sens_thresh (the same at every keep)
    monkeypatch.setenv("SPECTRA_SENS_BN_RECAL", "8")
    on = plan_agent.NetInstance.from_env(env, "toy.pt", None, None, zero=("sens",), with_cost=True, with_curves=True)
    assert calls == [8] * ((1 + groups) * (1 + keeps))
    assert set(on.sens) == set(off.sens) and any(abs(on.sens[row] - off.sens[row]) > 1e-6 for row in on.sens)
    assert any(abs(on.curves["loss"][row][q] - off.curves["loss"][row][q]) > 1e-6
               for row in on.sens for q in on.curves["qs"])
    assert on.cost == off.cost and on.curves["raw"] == off.curves["raw"]   # the sizes saved do not depend on it
    # the residual's prior (the floored sens rule's weights) and the menu's four rules, as the trainer reads them
    res, cfg = ("sens", 0.5), plan_trainer.config()
    prior_on, prior_off = plan_trainer.prior_of(on, res, "flops"), plan_trainer.prior_of(off, res, "flops")
    assert prior_on == plan_agent.prior_weights("sens", on.pm.rows, on.sens) != prior_off
    at_on = plan_trainer.menu_at(on, {"kinds": MENU}, res, 0.5, cfg, "flops", 2)
    at_off = plan_trainer.menu_at(off, {"kinds": MENU}, res, 0.5, cfg, "flops", 2)
    by_rule = dict(zip(MENU, zip(at_on["rules"], at_off["rules"])))
    assert by_rule["sens"][0] == prior_on and by_rule["sens"][0] != by_rule["sens"][1]
    assert by_rule["sens_cost"][0] != by_rule["sens_cost"][1]
    assert by_rule["uniform"][0] == by_rule["uniform"][1]                   # no measurement in the even rule
    curve_on = alloc_walk.probe_curves(on.pm.rows, on.curves["qs"], on.curves["loss"], on.curves["raw"], "flops")
    assert by_rule["sens_thresh"][0] == alloc_walk.curve_weights(
        "sens_thresh", curve_on, {row: max(0.1, min(1.0, 2 / on.pm.widths0[row])) for row in on.pm.rows},
        on.cost_model("flops").total0, 0.5, on.pm.rows)[3]
    # (2) the catalog states' sensitivity columns: NetworkEnv's own reader, on the same origin
    from src.NetworkEnv import NetworkEnv
    reader = types.SimpleNamespace(selected_net_path="toy.pt", current_model=model, train_loader=env.train_loader,
                                   conf=env.conf, _input_shape=lambda: SHAPE)
    del calls[:]
    columns_on = NetworkEnv._group_sensitivity_features(reader)
    assert calls and set(calls) == {8} and columns_on is not None
    monkeypatch.delenv("SPECTRA_SENS_BN_RECAL")
    reader._sens_cache = {}
    del calls[:]
    columns_off = NetworkEnv._group_sensitivity_features(reader)
    assert calls == [] and not torch.equal(columns_on, columns_off)
    # (3) the evaluation measures the same prior under the same flag: the frozen agent's rule is the trainer's
    path = _save(tmp_path, plan_agent.PlanPolicy(63), "res", **RESIDUAL_META)
    _w, info_off = plan_agent.plan_for_env(env, 0.5, path, kappa=0.5, budget="flops")
    monkeypatch.setenv("SPECTRA_SENS_BN_RECAL", "8")
    _w, info_on = plan_agent.plan_for_env(env, 0.5, path, kappa=0.5, budget="flops")
    assert info_on["prior"]["weights"] == prior_on and info_off["prior"]["weights"] == prior_off


def test_a_policy_trained_with_sens_bn_recal_is_refused_by_an_evaluation_without_it_and_back(monkeypatch, tmp_path,
                                                                                            v10_env):
    assert fortify.plan_state_contract()["sens_bn_recal"] == 0
    first, second = _menu_instance(), _menu_instance()   # built with the flag off (the toy's costs are measured once)
    monkeypatch.setenv("SPECTRA_SENS_BN_RECAL", "8")
    assert fortify.plan_state_contract()["sens_bn_recal"] == 8
    _l, _r, with_it = _go(monkeypatch, tmp_path / "with", first, SPECTRA_PLAN_CONTRACT="1", **T1)
    monkeypatch.delenv("SPECTRA_SENS_BN_RECAL")
    _l, _r, without = _go(monkeypatch, tmp_path / "without", second, SPECTRA_PLAN_CONTRACT="1", **T1)
    assert with_it["state_contract"]["sens_bn_recal"] == 8 and without["state_contract"]["sens_bn_recal"] == 0
    assert {k: v for k, v in with_it["state_contract"].items() if k != "sens_bn_recal"} == \
        {k: v for k, v in without["state_contract"].items() if k != "sens_bn_recal"}
    _clear(monkeypatch)
    monkeypatch.setattr(utils, "print_flush", lambda *a, **k: None)
    env, _model, _plan = _origin(monkeypatch)
    trained, plain = str(tmp_path / "with" / "policy_latest.pt"), str(tmp_path / "without" / "policy_latest.pt")
    with monkeypatch.context() as trap:                                     # refused before anything is measured
        trap.setattr(group_sensitivity, "calibration_batches", lambda *a, **k: pytest.fail("refused before measuring"))
        with pytest.raises(ValueError, match=r"the plan agent at .*policy_latest\.pt was trained under another state "
                                             r"contract: sens_bn_recal=8 \(here 0\)\."):
            plan_agent.plan_for_env(env, 0.58, trained, kappa=0.6, budget="flops")
        trap.setenv("SPECTRA_SENS_BN_RECAL", "4")
        with pytest.raises(ValueError, match=r"another state contract: sens_bn_recal=8 \(here 4\)\."):
            plan_agent.plan_for_env(env, 0.58, trained, kappa=0.6, budget="flops")
        trap.setenv("SPECTRA_SENS_BN_RECAL", "8")
        with pytest.raises(ValueError, match=r"another state contract: sens_bn_recal=0 \(here 8\)\."):
            plan_agent.plan_for_env(env, 0.58, plain, kappa=0.6, budget="flops")
    # each plans under its own measurement
    widths_plain, _i = plan_agent.plan_for_env(env, 0.58, plain, kappa=0.6, budget="flops")
    monkeypatch.setenv("SPECTRA_SENS_BN_RECAL", "8")
    widths_trained, info = plan_agent.plan_for_env(env, 0.58, trained, kappa=0.6, budget="flops")
    assert set(widths_trained) == set(widths_plain) and abs(info["kept"] - 0.58) < 0.1
    # a chained job under another measurement is another run, and so is a warm start from one
    meta = {key: value for key, value in with_it.items() if key not in ("state_dict", "feature_dim", "encoder")}
    other = {**meta, "state_contract": without["state_contract"]}
    with pytest.raises(ValueError, match="state_contract="):
        plan_trainer.check_resume(meta, other, "/s.pt")
    with pytest.raises(ValueError, match=r"SPECTRA_PLAN_INIT=.* another state contract: sens_bn_recal=8 \(here 0\)"):
        plan_trainer.warm_start(plan_agent.PlanPolicy(63), with_it, other, trained)


# ------------------------------------------------------------------ (C) the averaged weights at evaluation


def test_an_evaluation_plans_with_the_averaged_weights_and_the_head_of_the_checkpoint(monkeypatch, tmp_path, v10_env):
    inst = _menu_instance("synthetic")
    _clear(monkeypatch)
    lines, _records = _job(monkeypatch, tmp_path / "train", inst, **MENU_LINE, **HEC_KP, SPECTRA_PLAN_BUDGET="flops",
                           SPECTRA_PLAN_PROXY="cut", SPECTRA_PLAN_LR="0.05", SPECTRA_PLAN_CONTRACT="1")
    assert lines[0].endswith(" | av2: split=1 ema=0.999 lr_schedule=cosine menu_bound=4 menu_entropy=0.05 "
                             "menu_kappa=bins:5@0.15-0.85 menu_share_floor=0.031 menu_log=1 "
                             "kappa_points=0.45,0.2:0.5:0.05 contract=1")
    ema_path, last_path = str(tmp_path / "train" / "policy_ema_latest.pt"), str(tmp_path / "train" / "policy_latest.pt")
    ema, last = plan_agent.read_blob(ema_path), plan_agent.read_blob(last_path)
    assert _equal(plan_agent.read_blob(str(tmp_path / "train" / "policy_ema_it00006.pt")), ema)
    assert ema["weights"] == "ema" and ema["ema_updates"] == 3 and "weights" not in last
    assert not _equal(ema["state_dict"], last["state_dict"])
    # the file carries the whole head: nothing of it is left to the evaluation's flags
    bins = {"kind": "bins", "n": 5, "lo": pytest.approx(0.15), "hi": 0.85}
    for blob in (ema, last):
        assert blob["menu"] == list(MENU) and blob["menu_bound"] == 4.0 and blob["menu_kappa"] == bins
        assert blob["menu_share_floor"] == 0.031 and blob["menu_entropy"] == 0.05 and blob["split"] is True
        assert blob["state_contract"]["layout"] == [list(entry) for entry in LAYOUT]
    # an evaluation job: the menu's flag (the checkpoint's own rules), none of the trainer's
    _clear(monkeypatch)
    monkeypatch.setenv("SPECTRA_PLAN_MENU", MENU_FLAG)
    out = []
    monkeypatch.setattr(utils, "print_flush", lambda s, *a, **k: out.append(str(s)))
    env, _model, _plan = _origin(monkeypatch)
    policy = plan_agent.policy_of(ema)
    assert policy.menu_bound == 4.0 and policy.menu_kappa == ema["menu_kappa"] and not policy.training
    assert _equal(dict(policy.state_dict()), ema["state_dict"]) and "kappa_shift.weight" in ema["state_dict"]
    monkeypatch.setattr(plan_agent.NetInstance, "from_env", FROM_ENV)        # the train job above left its stand-in
    _seed_all(5)
    origin = plan_agent.NetInstance.from_env(env, "toy.pt", None, None, zero=(), with_cost=True, with_curves=True)
    plans = {}
    for kappa, target in ((0.2, 0.18), (0.6, 0.58)):                        # the walk's target minus its undershoot
        _seed_all(5)
        widths, info = plan_agent.plan_for_env(env, target, ema_path, kappa=kappa, budget="flops")
        with torch.no_grad():
            want = policy.menu_logits(origin.state_at(kappa, "flops"), info["menu"]["x"])
            pooled = policy.encoder(origin.state_at(kappa, "flops")).mean(dim=0)
            by_hand = 4.0 * torch.tanh(policy.menu_head(torch.cat([
                pooled + policy.kappa_shift.weight[plan_agent.kappa_bin(kappa, ema["menu_kappa"])],
                torch.tensor(info["menu"]["x"])])) / 4.0)
        assert info["menu"]["psi"] == want.tolist() and max(abs(v) for v in want.tolist()) <= 4.0
        torch.testing.assert_close(want, by_hand)                           # the bound and the budget's bin: the file's
        assert info["menu"]["pi"] == plan_agent.menu_shares(info["menu"]["psi"], 0.031)
        assert info["policy"] == "train/policy_ema_latest.pt" and info["kind"] == "agent"
        _seed_all(5)
        _w, info_last = plan_agent.plan_for_env(env, target, last_path, kappa=kappa, budget="flops")
        assert info_last["menu"]["psi"] != info["menu"]["psi"]              # the last iterate is another policy
        assert info_last["policy"] == "train/policy_latest.pt"
        plans[kappa] = (widths, info["menu"]["psi"], info["menu"]["pi"])
    assert plan_agent.kappa_bin(0.2, ema["menu_kappa"]) == 0 and plan_agent.kappa_bin(0.6, ema["menu_kappa"]) == 3
    assert plans[0.2][1] != plans[0.6][1]
    assert not any("plan agent weights" in line for line in out)            # no flag, no line
    # trainer flags in the evaluation's environment change nothing: the head is the checkpoint's
    for key, value in {"SPECTRA_PLAN_MENU_BOUND": "9", "SPECTRA_PLAN_MENU_KAPPA": "film:3", "SPECTRA_PLAN_SPLIT": "0",
                       "SPECTRA_PLAN_MENU_ENT": "0.5", "SPECTRA_PLAN_EMA": "0.5", "SPECTRA_PLAN_MENU_INIT": "1",
                       "SPECTRA_PLAN_MENU_SHARE_FLOOR": "0.2", "SPECTRA_PLAN_MENU_SIGMA": "9"}.items():
        monkeypatch.setenv(key, value)
    _seed_all(5)
    widths, info = plan_agent.plan_for_env(env, 0.58, ema_path, kappa=0.6, budget="flops")
    assert (widths, info["menu"]["psi"], info["menu"]["pi"]) == plans[0.6]
    for key in list(os.environ):
        if key.startswith("SPECTRA_PLAN_") and key != "SPECTRA_PLAN_MENU":
            monkeypatch.delenv(key)
    # SPECTRA_PLAN_AGENT_WEIGHTS: the evaluation says which weights it expects; the other file is refused, unmeasured
    monkeypatch.setenv("SPECTRA_PLAN_AGENT_WEIGHTS", "ema")
    del out[:]
    _seed_all(5)
    widths, info = plan_agent.plan_for_env(env, 0.58, ema_path, kappa=0.6, budget="flops")
    assert (widths, info["menu"]["psi"], info["menu"]["pi"]) == plans[0.6]
    assert [line for line in out if "plan agent weights" in line] == [
        "[alloc] plan agent weights: ema (3 updates at decay 0.999), train/policy_ema_latest.pt"]
    with monkeypatch.context() as trap:
        trap.setattr(group_sensitivity, "calibration_batches", lambda *a, **k: pytest.fail("refused before measuring"))
        with pytest.raises(ValueError, match=r"the plan agent at .*policy_latest\.pt holds the last-iterate weights, "
                                             r"but SPECTRA_PLAN_AGENT_WEIGHTS=ema; point SPECTRA_PLAN_AGENT at the "
                                             r"run's policy_ema_latest\.pt or policy_ema_it<N>\.pt"):
            plan_agent.plan_for_env(env, 0.58, last_path, kappa=0.6, budget="flops")
        trap.setenv("SPECTRA_PLAN_AGENT_WEIGHTS", "last")
        with pytest.raises(ValueError, match=r"policy_ema_latest\.pt holds the averaged \(ema\) weights, but "
                                             r"SPECTRA_PLAN_AGENT_WEIGHTS=last"):
            plan_agent.plan_for_env(env, 0.58, ema_path, kappa=0.6, budget="flops")
    monkeypatch.setenv("SPECTRA_PLAN_AGENT_WEIGHTS", "last")
    del out[:]
    _seed_all(5)
    plan_agent.plan_for_env(env, 0.58, last_path, kappa=0.6, budget="flops")
    assert [line for line in out if "plan agent weights" in line] == [
        "[alloc] plan agent weights: last iterate, train/policy_latest.pt"]
    assert plan_agent.check_weights({}, "last") == "last iterate"            # a checkpoint from before AGENT-V2
    with pytest.raises(ValueError, match="holds the last-iterate weights"):
        plan_agent.check_weights({}, "ema")
    # the alloc walk reads the path it is given, and nothing else
    monkeypatch.setenv("SPECTRA_PLAN_AGENT", ema_path)
    assert alloc_walk.agent_path() == ema_path


# ------------------------------------------------------------------ (D) the check script


def _check_script():
    if not SCRIPT.is_file():
        pytest.skip(f"{SCRIPT} is not beside this tree")
    spec = importlib.util.spec_from_file_location("c2_check_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_check_script_reads_its_tsv_and_scores_rows_with_the_trainers_own_calls(monkeypatch, tmp_path, small_batch):
    check = _check_script()
    inst = _toy_instance()
    w1, w2 = _plan_widths(inst), _plan_widths(inst, slope=-0.1)
    rows, widths0 = inst.pm.rows, inst.pm.widths0
    # the widths cell: rows as keys, pairs, a partial table (the rest kept whole), and what is refused
    full = json.dumps({str(row): width for row, width in w1.items()})
    assert check.parse_widths(full, rows, widths0) == (w1, 0)
    assert check.parse_widths(json.dumps([[row, width] for row, width in w1.items()]), rows, widths0) == (w1, 0)
    some = {rows[0]: 2, rows[3]: 3}
    widths, whole = check.parse_widths(json.dumps({str(k): v for k, v in some.items()}), rows, widths0)
    assert whole == len(rows) - 2 and widths == {**{row: widths0[row] for row in rows}, **some}
    span = rf"not a whole number in 1\.\.{widths0[rows[0]]}"
    for bad, text in ((json.dumps({"9999": 2}), "not planned groups"), (json.dumps({str(rows[0]): 0}), span),
                      (json.dumps({str(rows[0]): widths0[rows[0]] + 1}), span), (json.dumps({str(rows[0]): 2.5}), span),
                      ("{}", "non-empty"), ("[1, 2]", "pairs"), (json.dumps({"conv1": 3}), "keyed by names")):
        with pytest.raises(ValueError, match=text):
            check.parse_widths(bad, rows, widths0)
    names = {id(module): name for name, module in inst.model.named_modules()}
    group, row = inst.plan[0]
    table = {names[id(group.producers[0])]: 2}
    named, whole = check.parse_widths(json.dumps(table), rows, widths0, named=lambda t: check.named_widths(inst, t))
    assert named[int(row)] == 2 and whole == len(rows) - 1
    assert check.trace_value("0.5432") == 0.5432 and check.trace_value("54.32") == pytest.approx(0.5432)
    with pytest.raises(ValueError):
        check.trace_value("-1")
    # the TSV
    tsv = tmp_path / "plans.tsv"
    header = "net_path\tdataset\twidths_json\tseed\ttrace125_val\tnote\n"
    tsv.write_text(header + f"/zoo/toy.pt\tcifar-10\t{full}\t5\t0.25\tfirst\n"
                   + f"/zoo/toy.pt\tcifar-10\t{json.dumps({str(r): w for r, w in w2.items()})}\t5\t12.5\tsecond\n"
                   + "/zoo/toy.pt\tcifar-10\t{\"9999\": 2}\t5\t0.1\tbad\n", encoding="utf-8")
    read = check.read_rows(str(tsv))
    assert [r["row"] for r in read] == [1, 2, 3] and read[0]["seed"] == "5" and set(read[0]) == {"row", *check.REQUIRED}
    (tmp_path / "short.tsv").write_text("net_path\tseed\n/zoo/toy.pt\t5\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="missing column"):
        check.read_rows(str(tmp_path / "short.tsv"))
    # the scoring: the trainer's two calls per row, one draw of the batches for the rows of one network and seed
    draws, real_batches = [], inst.batches
    inst.batches = lambda proxy, seed: draws.append((proxy, seed)) or real_batches(proxy, seed)
    said = []
    results = check.score_rows({"toy.pt": inst}, read, "pr2", say=said.append)
    assert draws == [("pr2", 5)] and [r["status"] for r in results] == ["ok", "ok", "FAILED"]
    batches = real_batches("pr2", 5)
    for result, widths, trace in zip(results, (w1, w2), (0.25, 0.125)):
        want = inst.origin_val + inst.reward(widths, "pr2", batches) / 100.0
        assert result["proxy_val"] == pytest.approx(want) and result["trace_val"] == pytest.approx(trace)
        assert result["diff_pp"] == pytest.approx(100.0 * (want - trace))
        assert result["kept_params"] == pytest.approx(inst.pm.kept(widths)) and result["kept_whole"] == 0
    assert "not planned groups" in results[2]["note"] and len(said) == 3
    assert said[0].startswith("[c2check] row 1 toy.pt seed=5 | pr2 val ") and " | trace125 val 0.2500 | diff " in said[0]
    assert said[2].startswith("[c2check] row 3 toy.pt seed=5 | FAILED: ValueError: rows [9999]")
    # the verdict: every row scored and within the bar, and a recipe line naming the steps, the lr and the batch
    good = [dict(r, diff_pp=d) for r, d in zip(results[:2], (0.4, -1.2))]
    del said[:]
    assert check.verdict(good, "pr2", inst.recipe_line, 1.5, batch=16, say=said.append) is True
    assert said[-1] == "C2 CHECK PASS" and "largest |diff| 1.20 pp against the bar 1.5 pp" in said[-2]
    assert check.verdict(good, "pr2", inst.recipe_line, 1.0, batch=16, say=said.append) is False      # past the bar
    assert check.verdict(results, "pr2", inst.recipe_line, 99.0, batch=16, say=said.append) is False  # a failed row
    assert check.verdict(good, "pr2", inst.recipe_line, 1.5, say=said.append) is False                # batch 256 unnamed
    assert check.verdict(good, "pr2", inst.recipe_line, 1.5, lr="0.02", batch=16, say=said.append) is False
    assert check.verdict([], "pr2", None, 1.5, say=said.append) is False and said[-1] == "C2 CHECK FAIL"
    assert check.verdict(good, "pr125", _recipe(125, 196, batch=256, loader="GpuCropFlipLoader", aug="loader"), 1.5,
                         say=said.append) is True                                                     # the registered line
    out = tmp_path / "rows.tsv"
    check.write_results(str(out), results)
    table = [line.split("\t") for line in out.read_text(encoding="utf-8").splitlines()]
    assert table[0] == list(check.OUT_COLUMNS) and len(table) == 4 and table[3][4] == "FAILED"


def test_check_script_builds_its_catalog_and_replays_a_trainer_jobs_settings(monkeypatch, tmp_path):
    check = _check_script()
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"/zoo/a_net.pt": ["resnet", "/zoo/resnet.py", "cifar-100", {"width": 4}],
                                   "/zoo/b_net.pt": ["vgg", "/zoo/vgg.py", "cifar-10"],
                                   "/zoo/c_net.pt": ["vgg", "/zoo/vgg.py", "cifar-100"]}), encoding="utf-8")
    rows = [{"row": 1, "net_path": "/zoo/a_net.pt", "dataset": "cifar-100"},
            {"row": 2, "net_path": "c_net.pt", "dataset": "cifar-100"},
            {"row": 3, "net_path": "/zoo/a_net.pt", "dataset": "cifar-100"}]
    target = tmp_path / "one_off.json"
    entries, datasets = check.build_catalog(rows, [str(catalog)], str(target))
    assert list(entries) == ["/zoo/a_net.pt", "/zoo/c_net.pt"] and datasets == ["cifar-100"]
    assert json.loads(target.read_text(encoding="utf-8")) == entries
    with pytest.raises(SystemExit, match="matches 0 catalog entries"):
        check.build_catalog([{"row": 1, "net_path": "/zoo/d_net.pt", "dataset": "cifar-10"}], [str(catalog)], str(target))
    with pytest.raises(SystemExit, match="dataset 'cifar-10', but the catalog entry of a_net.pt names 'cifar-100'"):
        check.build_catalog([{"row": 1, "net_path": "/zoo/a_net.pt", "dataset": "cifar-10"}], [str(catalog)], str(target))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "argv": ["a2c_agent_reinforce_runner.py", "--input", "/old/in.json", "--database", "/old/db.json", "--datasets",
                 "cifar-10", "cifar-100", "--passes", "2", "--seed", "42"],
        "spectra_env": {"SPECTRA_PLAN_TRAIN": "1", "SPECTRA_PLAN_PROXY": "cut", "SPECTRA_PLAN_K": "8",
                        "SPECTRA_PLAN_INSTANCES": "24000", "SPECTRA_PLAN_RESUME": "/old/state.pt",
                        "SPECTRA_PLAN_STATE": "1", "SPECTRA_PLAN_MAX_MINUTES": "2800", "SPECTRA_RUN_DIR": "/old/run",
                        "SPECTRA_JOB_NAME": "old", "SPECTRA_VAL_FROM_TEST": "1", "SPECTRA_BATCH_SIZE": "256"}}),
        encoding="utf-8")
    saved = dict(os.environ)
    try:
        os.environ["SPECTRA_LEFTOVER"] = "1"                                # the caller's own switches do not leak in
        argv = check.replay(str(manifest), [], str(target), ["cifar-100"], str(tmp_path / "run"), "pr125",
                            {"SPECTRA_SENS_BN_RECAL": "8"})
        env = {key: value for key, value in os.environ.items() if key.startswith("SPECTRA_")}
    finally:
        os.environ.clear()
        os.environ.update(saved)
    assert argv == ["a2c_agent_reinforce_runner.py", "--input", str(target), "--database", str(target), "--datasets",
                    "cifar-100", "--passes", "2", "--seed", "42"]
    assert env == {"SPECTRA_PLAN_TRAIN": "1", "SPECTRA_PLAN_PROXY": "pr125", "SPECTRA_PLAN_K": "8",
                   "SPECTRA_PLAN_INSTANCES": "0", "SPECTRA_VAL_FROM_TEST": "1", "SPECTRA_BATCH_SIZE": "256",
                   "SPECTRA_INPUT": str(target), "SPECTRA_DATABASE": str(target), "SPECTRA_RUN_DIR": str(tmp_path / "run"),
                   "SPECTRA_RUN_ID": "run", "SPECTRA_SKIP_EVAL_TRAIN": "1", "SPECTRA_DATASET_NAMES": "cifar-100",
                   "SPECTRA_SENS_BN_RECAL": "8"}
    # a zero-instance train is what hands the script the trainer's own instances: the trainer takes the setting
    monkeypatch.setenv("SPECTRA_PLAN_INSTANCES", "0")
    monkeypatch.setenv("SPECTRA_PLAN_PROXY", "pr125")
    assert plan_trainer.config().instances == 0 and plan_trainer.config().proxy == "pr125"


def test_a_zero_instance_train_reads_the_origins_and_hands_them_to_its_summary(monkeypatch, tmp_path, v10_env,
                                                                               small_batch):
    """The check script's mechanism: under SPECTRA_PLAN_INSTANCES=0 the trainer builds its instances as a train does,
    trains nothing and calls its closing summary with them; the script puts its scoring there."""
    inst = _toy_instance()
    inst.create_handler = _handler
    lines = _prepare(monkeypatch, tmp_path, inst, SPECTRA_PLAN_PROXY="pr2", SPECTRA_PLAN_INSTANCES="0")
    handed = []
    monkeypatch.setattr(plan_trainer, "summary", lambda policy, instances, cfg, log, *rest: handed.append(instances))
    plan_trainer.run(None, SHARD)
    assert handed == [[inst]] and any(line.startswith("[plan] DONE 0 instances") for line in lines)
    assert any(line.startswith("[plan] pr check: pr2 on 1 networks") for line in lines)
    assert not any(line.startswith(("[plan] it=", "[plan] pr recipe")) for line in lines)
    check = _check_script()
    widths = _plan_widths(inst)
    rows = [{"row": 1, "net_path": "toy.pt", "dataset": "x", "seed": "3", "trace125_val": "0.1",
             "widths_json": json.dumps({str(row): width for row, width in widths.items()})}]
    results = check.score_rows({i.name: i for i in handed[0]}, rows, "pr2", say=lambda line: None)
    assert results[0]["status"] == "ok" and results[0]["reward_pp"] == pytest.approx(
        inst.reward(widths, "pr2", inst.batches("pr2", 3)))
