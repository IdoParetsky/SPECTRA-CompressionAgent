"""
WREG (queue row WREG, 3 Dec 2026): a weighted-regression update with a trust region in the plan trainer,
``SPECTRA_PLAN_WREG=<kind>:<E>:<eps_w>:<eps_kl>`` (default off; the block in ``src/plan_trainer.py`` documents it).

* With the flag unset the trainer is the trainer of blob e28f9873 (HEAD before WREG): its ``run`` is executed beside the
  reference file's own (``SPECTRA_WREG_REF_TRAINER``, default ``/home/paretsky/scratch_audit/_wreg_ref/src/plan_trainer.py``,
  checked against the blob) on the lines of record (the menu line included), and every log line, record, checkpoint and
  trainer state is compared.  Without the reference file that test is skipped; the one beside it (no ``wreg`` anywhere)
  always runs.
* With it set: the grammar and every refusal (before any origin is read); ``wreg_weights`` alone (the KL of the top half's
  weights from uniform equals ``eps_w``, zero outside the top half, scale-free, ties, the one-hot ``top1``); the live
  gradient equal to the hand-built one on both lines; the trust region (steps taken, the KL measured, the averaged weights
  once per batch, no reward read and no generator drawn from by the extra steps); the extra steps' arithmetic on a fake
  policy; the entropy bonus and the logits' term on the menu line; a stopped-and-resumed run equal to the uninterrupted
  one (mid-batch and closing states too), and a resume under another WREG setting refused; the meta.

CPU only, no datasets.  python -m pytest tests/test_wreg.py -v
"""

import hashlib
import importlib.util
import json
import math
import os
import sys
import types
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.test_pruning import _init_static_conf  # noqa: E402

_init_static_conf()

from tests.test_plan_agent import V10_FLAGS  # noqa: E402,F401  (the v10_env fixture's flags)
from tests.test_plan_menu import MENU_FLAG, T1  # noqa: E402,F401
from tests.test_v25_plan_resume import _equal, _keep_states, _prepare, _steps, _weights  # noqa: E402
from tests.test_v25_plan_resume import _its as _line_its, _run as _job  # noqa: E402
from tests.test_agent_v2 import (AV2_FLAGS, FLAG_PREFIXES, LINES_OF_RECORD, MENU_LINE, SHARD, _clear,  # noqa: E402
                                 _go, _its, _menu_instance, _same_folder, _timeless)
from src import plan_agent, plan_trainer  # noqa: E402
import src.run_recorder as recorder  # noqa: E402
import src.utils as utils  # noqa: E402

REF_BLOB = "e28f9873f3d10d93005aecaba0c61aedfd7b0cca"
REF_PATH = os.environ.get("SPECTRA_WREG_REF_TRAINER") or "/home/paretsky/scratch_audit/_wreg_ref/src/plan_trainer.py"
SPEC = "vmpo:4:0.5:0.02"
LINE_FLAGS = {"direct": {}, "residual": dict(T1), "menu": dict(MENU_LINE)}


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


def _blob(path):
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


@pytest.fixture(scope="module")
def ref():
    """The trainer of blob e28f9873 as a second module (the same ``plan_agent`` and ``utils`` underneath)."""
    if not os.path.isfile(REF_PATH):
        pytest.skip(f"no reference trainer at {REF_PATH} (set SPECTRA_WREG_REF_TRAINER)")
    assert _blob(REF_PATH) == REF_BLOB, f"{REF_PATH} is not blob {REF_BLOB}"
    spec = importlib.util.spec_from_file_location("plan_trainer_e28f9873", REF_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _wreg_run(monkeypatch, folder, spec, line="direct", instances=4, **more):
    """One trainer job under WREG ``spec`` (K = 4, BATCH = 2, lr 0.01 unless ``more`` says otherwise)."""
    flags = {"SPECTRA_PLAN_WREG": spec, "SPECTRA_PLAN_LR": "0.01", **LINE_FLAGS[line], **more}
    return _go(monkeypatch, folder, _menu_instance(), instances=instances, **flags)


# ------------------------------------------------------------------ 1. flag unset: the trainer of e28f9873, to the bit

_AV2_ON = {"SPECTRA_PLAN_EMA": "0.9", "SPECTRA_PLAN_LR_SCHEDULE": "cosine", "SPECTRA_PLAN_ADV": "rank",
           "SPECTRA_PLAN_GNORM": "sqrt", "SPECTRA_PLAN_MIRROR": "1"}
_AV2_MENU = {"SPECTRA_PLAN_EMA": "0.9", "SPECTRA_PLAN_LR_SCHEDULE": "cosine", "SPECTRA_PLAN_MENU_BOUND": "4",
             "SPECTRA_PLAN_MENU_ENT": "0.05", "SPECTRA_PLAN_MENU_KAPPA": "bins", "SPECTRA_PLAN_SPLIT": "1"}
IDENTITY = {**LINES_OF_RECORD,
            "residual_av2": {**LINES_OF_RECORD["residual"], **_AV2_ON},
            "menu_av2": {**LINES_OF_RECORD["menu"], **_AV2_MENU}}


@pytest.mark.parametrize("line", list(IDENTITY))
def test_flag_unset_the_trainer_is_the_trainer_of_blob_e28f9873_to_the_bit(monkeypatch, tmp_path, v10_env, ref, line):
    """One job per trainer (the reference file's ``run`` and this tree's), the same instance, every global generator
    seeded alike (the reward draws from all three): the same log lines, records, checkpoints and resumable state."""
    out = {}
    for name, module in (("ref", ref), ("now", plan_trainer)):
        _clear(monkeypatch)
        inst = _menu_instance("synthetic")
        lines = _prepare(monkeypatch, tmp_path / name, inst, **IDENTITY[line])
        monkeypatch.setattr(module, "out_dir", lambda folder=str(tmp_path / name): folder)
        assert not any(os.environ.get(f"SPECTRA_PLAN_{flag}") for flag in AV2_FLAGS + ("EXIT", "WREG")) or "av2" in line
        module.run(None, SHARD)
        out[name] = [_timeless(text, tmp_path / name) for text in lines]
    assert out["ref"] == out["now"]
    assert " wreg=" not in out["now"][0] and any(text.startswith("[plan] DONE ") for text in out["now"])
    _same_folder(tmp_path / "ref", tmp_path / "now")
    state = plan_agent.read_blob(str(tmp_path / "now" / "trainer_state.pt"))
    assert "wreg" not in state["meta"] and "wreg" not in (state.get("av2") or {})
    steps = _its([json.loads(text) for text in open(tmp_path / "now" / "plan_train.jsonl", encoding="utf-8")])
    assert sum(abs(r["loss"]) > 1e-3 for r in steps) >= 4 and not any("wreg" in r for r in steps)  # not zeros


@pytest.mark.parametrize("line", ["direct", "residual", "menu"])
def test_flag_unset_or_empty_nothing_says_wreg_and_the_helpers_are_as_before(monkeypatch, tmp_path, v10_env, line):
    """No ``wreg`` in a line, a record, the checkpoint meta or the state; an empty flag is an unset one."""
    runs = {}
    for name, flags in (("unset", {}), ("empty", {"SPECTRA_PLAN_WREG": ""})):
        lines, records, blob = _go(monkeypatch, tmp_path / name, _menu_instance(), instances=4, SPECTRA_PLAN_STATE="1",
                                   **flags, **LINE_FLAGS[line])
        state = plan_agent.read_blob(str(tmp_path / name / "trainer_state.pt"))
        assert not any(" wreg=" in text or " | wreg" in text or text.startswith("[plan] wreg") for text in lines)
        assert "wreg" not in blob and "wreg" not in state["meta"]
        assert "wreg" not in (state.get("av2") or {}) and not any("wreg" in r for r in records)
        runs[name] = ([{k: v for k, v in r.items() if k != "seconds"} for r in records], blob["state_dict"])
    assert runs["unset"][0] == runs["empty"][0] and _equal(runs["unset"][1], runs["empty"][1])
    assert plan_trainer.av2_state() is None and plan_trainer.av2_state(None, None, None, None, None) is None
    assert plan_trainer.wreg_settings(plan_trainer.config()) is None


def test_av2_state_keeps_the_batch_only_under_wreg_and_a_state_without_it_is_refused():
    ema = plan_trainer.PolicyEma(plan_agent.PlanPolicy(63), 0.9)
    assert set(plan_trainer.av2_state(ema, None)) == {"ema", "adv_scale"}  # no wreg key without the batch
    batch = plan_trainer.WregBatch()
    assert plan_trainer.av2_state(wreg=batch) == {"ema": None, "adv_scale": None, "wreg": {"entries": []}}
    with pytest.raises(ValueError, match="carries no wreg"):
        plan_trainer.restore_av2({"done": 2}, "/s.pt", wreg=batch)
    with pytest.raises(ValueError, match="carries no wreg"):
        plan_trainer.restore_av2({"done": 2, "av2": {"ema": None}}, "/s.pt", wreg=batch)


def test_the_batch_state_round_trips_on_the_cpu():
    batch = plan_trainer.WregBatch()
    z, w = torch.arange(6.0).reshape(2, 3).requires_grad_(), torch.tensor([0.25, 0.75])
    batch.add(3, 0.5, "flops", z.detach(), None, w, 0.4, None, torch.ones(3), None, 0.0)
    batch.add(1, 0.4, "params", z.detach() + 1, z.detach()[:, :2], w, 0.4, [0.1, 0.2], torch.zeros(3), torch.ones(2), 0.05)
    state = batch.state()
    assert len(state["entries"]) == 2 and all(e[3].device.type == "cpu" for e in state["entries"])
    other = plan_trainer.WregBatch()
    other.load(state)
    assert _equal(other.state(), batch.state())
    batch.clear()
    assert batch.entries == [] and len(other.entries) == 2


# ------------------------------------------------------------------ 2. the grammar and its refusals


def test_the_spec_parses_and_every_malformed_one_is_refused(monkeypatch):
    cfg = plan_trainer.config()  # K = 8: n_top = 4, log 4 = 1.386
    assert plan_trainer.wreg_settings(cfg, None, {}) is None
    monkeypatch.setenv("SPECTRA_PLAN_WREG", "   ")
    assert plan_trainer.wreg_settings(cfg, None, {}) is None
    good = {SPEC: {"spec": SPEC, "kind": "vmpo", "steps": 4, "eps_w": 0.5, "eps_kl": 0.02},
            " VMPO:1:0.5:0 ": {"spec": "vmpo:1:0.5:0", "kind": "vmpo", "steps": 1, "eps_w": 0.5, "eps_kl": 0.0},
            "top1:1:0:0": {"spec": "top1:1:0:0", "kind": "top1", "steps": 1, "eps_w": 0.0, "eps_kl": 0.0},
            "TOP1:3:0.0:1e-3": {"spec": "top1:3:0:0.001", "kind": "top1", "steps": 3, "eps_w": 0.0, "eps_kl": 0.001},
            "vmpo:2:1.38:1e-12": {"spec": "vmpo:2:1.38:1e-12", "kind": "vmpo", "steps": 2, "eps_w": 1.38,
                                  "eps_kl": 1e-12}}
    for raw, want in good.items():
        monkeypatch.setenv("SPECTRA_PLAN_WREG", raw)
        assert plan_trainer.wreg_settings(cfg, None, {}) == want, raw
    bad = ["vmpo", "vmpo:4:0.5", "vmpo:4:0.5:0.02:1", "cem:4:0.5:0.02", "0", "off", "1", "vmpo::0.5:0.02",
           "vmpo:0:0.5:0.02", "vmpo:-1:0.5:0.02", "vmpo:2.5:0.5:0.02", "vmpo:two:0.5:0.02", "vmpo:4:x:0.02",
           "vmpo:4:0.5:y", "vmpo:4:nan:0.02", "vmpo:4:0.5:inf", "vmpo:4:inf:0.02", "vmpo:4:0:0.02",
           "vmpo:4:-0.1:0.02", "vmpo:4:1.3863:0.02", "vmpo:4:2:0.02", "top1:1:0.1:0", "top1:1:-0.5:0",
           "vmpo:1:0.5:-0.1", "vmpo:4:0.5:0", "top1:2:0:0", "vmpo:4:0.5:-0.02"]
    for raw in bad:
        monkeypatch.setenv("SPECTRA_PLAN_WREG", raw)
        with pytest.raises(ValueError, match="SPECTRA_PLAN_WREG"):
            plan_trainer.wreg_settings(cfg, None, {})


def test_the_vmpo_bound_is_the_top_halfs_log_size_of_this_runs_k(monkeypatch):
    monkeypatch.setenv("SPECTRA_PLAN_K", "4")  # n_top = 2: eps_w < log 2 = 0.6931
    monkeypatch.setenv("SPECTRA_PLAN_WREG", "vmpo:1:0.69:0")
    assert plan_trainer.wreg_settings(plan_trainer.config(), None, {})["eps_w"] == 0.69
    monkeypatch.setenv("SPECTRA_PLAN_WREG", "vmpo:1:0.7:0")
    with pytest.raises(ValueError, match="outside"):
        plan_trainer.wreg_settings(plan_trainer.config(), None, {})
    monkeypatch.setenv("SPECTRA_PLAN_K", "2")  # n_top = 1: no vmpo weights exist, top1 still does
    with pytest.raises(ValueError, match="outside"):
        plan_trainer.wreg_settings(plan_trainer.config(), None, {})
    monkeypatch.setenv("SPECTRA_PLAN_WREG", "top1:1:0:0")
    assert plan_trainer.wreg_settings(plan_trainer.config(), None, {})["kind"] == "top1"


_BLOCKED = [("MIRROR", "1", {}), ("ADV", "rank", {}), ("GNORM", "sqrt", {}),
            ("FS_GUARD", "2", {"SPECTRA_PLAN_PROXY": "fs4"}),
            ("SPLIT", "1", {**MENU_LINE}), ("MENU_SIGMA_ANNEAL", "1", {**MENU_LINE})]


@pytest.mark.parametrize("flag, value, more", _BLOCKED)
def test_wreg_beside_a_blocked_flag_is_refused_before_any_origin_is_read(monkeypatch, tmp_path, v10_env, flag, value, more):
    def origin(*args, **kwargs):
        pytest.fail("an origin was read")

    _clear(monkeypatch)
    monkeypatch.setattr(plan_agent.NetInstance, "from_env", classmethod(origin))
    monkeypatch.setattr(plan_trainer, "out_dir", lambda: str(tmp_path))
    for key, val in {"SPECTRA_PLAN_K": "4", "SPECTRA_PLAN_WREG": "vmpo:2:0.5:0.02", f"SPECTRA_PLAN_{flag}": value,
                     **more}.items():
        monkeypatch.setenv(key, val)
    with pytest.raises(ValueError, match=f"cannot be combined with SPECTRA_PLAN_{flag}"):
        plan_trainer.run(None, SHARD)


def test_wreg_beside_exit_is_refused_before_any_origin_is_read(monkeypatch, tmp_path, v10_env):
    def origin(*args, **kwargs):
        pytest.fail("an origin was read")

    _clear(monkeypatch)
    monkeypatch.setattr(plan_agent.NetInstance, "from_env", classmethod(origin))
    monkeypatch.setattr(plan_trainer, "out_dir", lambda: str(tmp_path))
    monkeypatch.setenv("SPECTRA_PLAN_K", "4")
    monkeypatch.setenv("SPECTRA_PLAN_EXIT", "cem:2:2:0.6:8:1")
    monkeypatch.setenv("SPECTRA_PLAN_WREG", "vmpo:2:0.5:0.02")
    with pytest.raises(ValueError, match="cannot be combined with SPECTRA_PLAN_EXIT"):
        plan_trainer.run(None, SHARD)
    monkeypatch.setenv("SPECTRA_PLAN_K", "4")
    cfg = plan_trainer.config()
    with pytest.raises(ValueError, match="cannot be combined with SPECTRA_PLAN_EXIT"):
        plan_trainer.wreg_settings(cfg, None, {}, {"spec": "cem:2:2:0.6:8:1"})


@pytest.mark.parametrize("key", [key for key, _flag in plan_trainer.WREG_BLOCKED])
def test_each_blocked_av2_key_is_named_by_the_parser(monkeypatch, key):
    monkeypatch.setenv("SPECTRA_PLAN_WREG", SPEC)
    with pytest.raises(ValueError, match="cannot be combined with SPECTRA_PLAN_"):
        plan_trainer.wreg_settings(plan_trainer.config(), None, {key: 1})


def test_a_malformed_spec_stops_the_run_before_any_origin_is_read(monkeypatch, tmp_path, v10_env):
    def origin(*args, **kwargs):
        pytest.fail("an origin was read")

    _clear(monkeypatch)
    monkeypatch.setattr(plan_agent.NetInstance, "from_env", classmethod(origin))
    monkeypatch.setattr(plan_trainer, "out_dir", lambda: str(tmp_path))
    monkeypatch.setenv("SPECTRA_PLAN_WREG", "vmpo:3:0.5:0")
    with pytest.raises(ValueError, match="E=3 needs eps_kl above 0"):
        plan_trainer.run(None, SHARD)


def test_the_compatible_flags_and_room_are_accepted_beside_wreg(monkeypatch):
    monkeypatch.setenv("SPECTRA_PLAN_WREG", SPEC)
    av2 = {"ema": 0.999, "lr_schedule": "cosine", "menu_bound": 4.0, "menu_entropy": 0.05, "kappa_points": 1,
           "sample": 1.0, "check": "1", "contract": True, "menu_kappa": {}, "menu_share_floor": 0.1,
           "room": {"signal": "spread", "t": 1.0, "mix": 0.1}}
    assert plan_trainer.wreg_settings(plan_trainer.config(), None, av2)["spec"] == SPEC


# ------------------------------------------------------------------ 3. the weights, alone

R8 = [0.3, -1.2, 2.0, 0.7, 1.1, -0.4, 0.05, 1.9]  # K = 8: the top half is the plans 2, 7, 4, 3 (in that order)
TOP8 = [2, 7, 4, 3]


def _kl(w, top):
    """KL(w || uniform over ``top``) of float weights, in float64."""
    n = len(top)
    return sum(float(w[i]) * math.log(n * float(w[i])) for i in top if float(w[i]) > 0)


@pytest.mark.parametrize("eps_w", [0.01, 0.2, 0.5, 1.0, 1.3])
def test_vmpo_weights_have_the_requested_kl_from_uniform_over_the_top_half(eps_w):
    r = torch.tensor(R8, dtype=torch.float64)
    w, info = plan_trainer.wreg_weights(r, "vmpo", eps_w)
    assert w.dtype == r.dtype and w.device == r.device and w.shape == r.shape
    assert abs(float(w.sum()) - 1.0) < 1e-12 and float(w.min()) >= 0.0
    assert all(float(w[i]) == 0.0 for i in range(8) if i not in TOP8)  # zero outside the top half
    assert abs(_kl(w, TOP8) - eps_w) < 1e-6
    assert float(w[2]) > float(w[7]) > float(w[4]) > float(w[3]) > 0.0  # monotone in the reward inside the top half
    assert info["eta"] > 0.0 and info["ess"] == pytest.approx(1.0 / float((w ** 2).sum()))
    assert 1.0 <= info["ess"] <= 4.0
    assert info["ess"] > plan_trainer.wreg_weights(r, "vmpo", eps_w * 1.1)[1]["ess"] if eps_w < 1.2 else True


def test_vmpo_weights_in_single_precision_keep_the_dtype_and_sum_to_one():
    r = torch.tensor(R8, dtype=torch.float32)
    w, info = plan_trainer.wreg_weights(r, "vmpo", 0.5)
    assert w.dtype == torch.float32 and abs(float(w.sum()) - 1.0) < 1e-6
    assert abs(_kl(w.double(), TOP8) - 0.5) < 1e-5


def test_vmpo_weights_are_the_same_under_a_positive_affine_map_of_the_rewards():
    r = torch.tensor(R8, dtype=torch.float64)
    for eps_w in (0.1, 0.8):
        a = plan_trainer.wreg_weights(r, "vmpo", eps_w)
        b = plan_trainer.wreg_weights(3.0 * r + 5.0, "vmpo", eps_w)
        c = plan_trainer.wreg_weights(1e-3 * r - 40.0, "vmpo", eps_w)
        assert torch.allclose(a[0], b[0], atol=1e-9) and torch.allclose(a[0], c[0], atol=1e-9)
        assert b[1]["eta"] == pytest.approx(3.0 * a[1]["eta"], rel=1e-6)  # eta carries the reward's units


def test_all_equal_rewards_give_uniform_weights_over_the_top_half_by_index():
    for k, top in ((8, [0, 1, 2, 3]), (4, [0, 1]), (5, [0, 1, 2])):  # n_top = ceil(K / 2)
        w, info = plan_trainer.wreg_weights(torch.full((k,), 0.7), "vmpo", 0.3)
        assert info["eta"] is None and info["ess"] == pytest.approx(float(len(top)))
        assert [float(v) for v in w] == pytest.approx([1.0 / len(top) if i in top else 0.0 for i in range(k)])


def test_a_top_half_that_reads_alike_is_uniform_too():
    r = torch.tensor([5.0, 5.0 + 1e-14, 5.0 - 1e-14, 5.0, -3.0, -4.0, -5.0, -6.0], dtype=torch.float64)
    w, info = plan_trainer.wreg_weights(r, "vmpo", 0.3)  # the top half spans 2e-14 <= 1e-12
    assert info["eta"] is None and all(float(w[i]) == pytest.approx(0.25) for i in range(4))


def test_ties_at_the_maximum_with_eps_w_above_the_bound_give_uniform_weights_over_the_tied_maxima():
    r = torch.tensor([3.0, 3.0, 1.0, 0.0, 2.0, -1.0, -2.0, 0.5], dtype=torch.float64)  # top half 0, 1, 4, 2; two tied
    bound = math.log(4 / 2)
    for eps_w in (bound, 1.0, 1.3):
        w, info = plan_trainer.wreg_weights(r, "vmpo", eps_w)
        assert info["eta"] == 0.0 and [float(v) for v in w] == [0.5, 0.5, 0, 0, 0, 0, 0, 0]
        assert info["ess"] == pytest.approx(2.0)
    w, info = plan_trainer.wreg_weights(r, "vmpo", 0.5)  # under the bound: the usual solution, the tied pair alike
    assert info["eta"] > 0 and float(w[0]) == float(w[1]) and abs(_kl(w, [0, 1, 4, 2]) - 0.5) < 1e-6
    assert float(w[0]) > float(w[4]) > float(w[2]) > 0


def test_a_tie_at_the_top_halfs_edge_goes_to_the_lower_index():
    r = torch.tensor([1.0, 4.0, 2.0, 2.0], dtype=torch.float64)  # K = 4: the top half is the 4.0 and one of the 2.0s
    w, _info = plan_trainer.wreg_weights(r, "vmpo", 0.3)
    assert float(w[1]) > float(w[2]) > 0.0 and float(w[3]) == 0.0 and float(w[0]) == 0.0


def test_top1_is_one_hot_on_the_first_maximum():
    w, info = plan_trainer.wreg_weights(torch.tensor([1.0, 5.0, 5.0, 2.0]), "top1", 0.0)
    assert [float(v) for v in w] == [0.0, 1.0, 0.0, 0.0] and info == {"eta": 0.0, "ess": 1.0}
    w, _info = plan_trainer.wreg_weights(torch.tensor([-3.0, -9.0, -3.5]), "top1", 0.0)
    assert [float(v) for v in w] == [1.0, 0.0, 0.0]
    w, _info = plan_trainer.wreg_weights(torch.zeros(4), "top1", 0.0)
    assert [float(v) for v in w] == [1.0, 0.0, 0.0, 0.0]


# ------------------------------------------------------------------ 4. the live gradient


def _spied_job(monkeypatch, folder, spec, line, instances=1, **more):
    """One job with spies: ``box`` the policy, ``seen`` (rewards, weights) per instance, ``hands`` the gradient (over the
    policy's parameters) of -sum_k w_k log_prob(plan k) at each ``plan_agent.log_prob`` call of the WREG loss (BATCH 1,
    so no division), ``ents`` the gradient of each entropy term, ``snaps`` the parameters' gradients at each clip."""
    box, seen, hands, ents, snaps = [], [], [], [], []
    with monkeypatch.context() as mp:
        class Spy(plan_agent.PlanPolicy):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                box.append(self)

        mp.setattr(plan_agent, "PlanPolicy", Spy)
        real_w, real_lp, real_ent, real_clip = (plan_trainer.wreg_weights, plan_agent.log_prob, plan_agent.menu_entropy,
                                                torch.nn.utils.clip_grad_norm_)

        def weights(r, kind, eps_w):
            out = real_w(r, kind, eps_w)
            seen.append((r.detach().clone(), out[0].clone()))
            return out

        def log_prob(z, mu, sigma):
            out = real_lp(z, mu, sigma)
            if seen and box:
                hand = -(seen[-1][1] * real_lp(z, mu, sigma)).sum()
                hands.append(torch.autograd.grad(hand, list(box[0].parameters()), retain_graph=True, allow_unused=True))
            return out

        def entropy(psi):
            out = real_ent(psi)
            ents.append(torch.autograd.grad(real_ent(psi), list(box[0].parameters()), retain_graph=True,
                                            allow_unused=True))
            return out

        def clip(params, *args, **kwargs):
            params = list(params)
            snaps.append([None if p.grad is None else p.grad.detach().clone() for p in params])
            return real_clip(params, *args, **kwargs)

        mp.setattr(plan_trainer, "wreg_weights", weights)
        mp.setattr(plan_agent, "log_prob", log_prob)
        mp.setattr(plan_agent, "menu_entropy", entropy)
        mp.setattr(torch.nn.utils, "clip_grad_norm_", clip)
        lines, records, _b = _wreg_run(monkeypatch, folder, spec, line, instances, SPECTRA_PLAN_BATCH="1", **more)
    return {"box": box, "seen": seen, "hands": hands, "ents": ents, "snaps": snaps, "lines": lines, "records": records}


def _total(grads_list, params):
    total = [torch.zeros_like(p) for p in params]
    for grads in grads_list:
        for acc, g in zip(total, grads):
            if g is not None:
                acc += g
    return total


@pytest.mark.parametrize("line", ["direct", "menu"])
@pytest.mark.parametrize("spec", ["top1:1:0:0", "vmpo:1:0.3:0"])
def test_the_live_gradient_is_that_of_minus_the_weighted_log_density_of_the_plans(monkeypatch, tmp_path, v10_env, line,
                                                                                  spec):
    """BATCH = 1, one instance, E = 1: the live gradient of every policy parameter is that of -sum_k w_k log_prob(plan k)
    (the scores' term, and on the menu line the logits' too), built by hand from the weights the trainer drew. Under
    top1 the weights are one-hot on the plan with the highest reward, so this is -log_prob(best plan)."""
    got = _spied_job(monkeypatch, tmp_path, spec, line)
    assert len(got["seen"]) == 1 and len(got["hands"]) == (2 if line == "menu" else 1) and len(got["snaps"]) == 1
    r, w = got["seen"][0]
    assert abs(float(w.sum()) - 1.0) < 1e-6
    if spec.startswith("top1"):
        assert int((w > 0).sum()) == 1 and int(w.argmax()) == int(r.argmax()) and float(w.sum()) == 1.0
    else:
        assert int((w > 0).sum()) == 2  # K = 4: the top two
    names = [n for n, _ in got["box"][0].named_parameters()]
    params = list(got["box"][0].parameters())
    want = _total(got["hands"], params)
    assert any(float(t.abs().sum()) > 0 for t in want)
    for name, p, grad, hand in zip(names, params, got["snaps"][0], want):
        grad = torch.zeros_like(p) if grad is None else grad
        assert torch.allclose(grad, hand, rtol=1e-4, atol=1e-7), name
    if line == "menu":  # the logits' term reaches the menu head
        head = got["snaps"][0][names.index("menu_head.weight")]
        assert head is not None and float(head.abs().sum()) > 0
    wreg = _its(got["records"])[0]["wreg"]
    assert wreg["steps"] == 1 and wreg["kl"] == 0.0
    if spec.startswith("top1"):
        assert wreg["eta"] == 0.0 and wreg["ess"] == 1.0
    else:
        assert wreg["eta"] > 0 and 1.0 < wreg["ess"] <= 2.0


# ------------------------------------------------------------------ 5. E steps per update: the trust region


@pytest.mark.parametrize("line", ["direct", "menu"])
def test_the_trust_region_stops_the_steps_and_the_averaged_weights_move_once_per_batch(monkeypatch, tmp_path, v10_env,
                                                                                      line):
    real_update = plan_trainer.PolicyEma.update
    runs = {}
    for name, spec in (("one", "vmpo:1:0.3:0"), ("tiny", "vmpo:4:0.3:1e-12"), ("wide", "vmpo:4:0.3:1e9")):
        counts = {"ema": 0, "reward": 0}

        def counted(self, policy, _counts=counts):
            _counts["ema"] += 1
            return real_update(self, policy)

        inst = _menu_instance()
        base = inst.reward

        def reward(widths, proxy, batches, _base=base, _counts=counts):
            _counts["reward"] += 1
            return _base(widths, proxy, batches)

        inst.reward = reward
        monkeypatch.setattr(plan_trainer.PolicyEma, "update", counted)
        _clear(monkeypatch)
        flags = {"SPECTRA_PLAN_WREG": spec, "SPECTRA_PLAN_LR": "0.01", "SPECTRA_PLAN_EMA": "0.9", **LINE_FLAGS[line]}
        lines, records, blob = _go(monkeypatch, tmp_path / name, inst, instances=5, **flags)
        runs[name] = {"lines": lines, "records": _its(records), "weights": blob["state_dict"], "counts": counts}
    for name, run in runs.items():
        # BATCH 2, five instances: batches close at the 2nd and 4th, the 5th is the closing partial step; the averaged
        # weights update once for each of the three, whatever E is
        assert run["counts"]["ema"] == 3, name
        closing = [r["wreg"] for i, r in enumerate(run["records"]) if i in (1, 3)]
        assert all("steps" in w and "kl" in w for w in closing)
        assert not any("steps" in r["wreg"] or "kl" in r["wreg"] for i, r in enumerate(run["records"]) if i not in (1, 3))
        assert all(set(r["wreg"]) >= {"eta", "ess"} and r["wreg"]["ess"] >= 1.0 for r in run["records"])
        it_lines = [t for t in run["lines"] if t.startswith("[plan] it=")]
        assert all(" | wreg ess=" in t for t in it_lines)
        assert [" steps=" in t and " kl=" in t for t in it_lines] == [False, True, False, True, False]
        assert any(t.startswith("[plan] wreg closing step after 5 instances: steps=") for t in run["lines"])
    assert [w["steps"] for w in (r["wreg"] for r in runs["one"]["records"][1::2])] == [1, 1]
    assert all(r["wreg"]["kl"] == 0.0 for r in runs["one"]["records"][1::2])
    assert [r["wreg"]["steps"] for r in runs["tiny"]["records"][1::2]] == [1, 1]  # KL after step 1 > 1e-12: stop at once
    assert all(r["wreg"]["kl"] > 1e-12 for r in runs["tiny"]["records"][1::2])
    assert [r["wreg"]["steps"] for r in runs["wide"]["records"][1::2]] == [4, 4]
    assert all(r["wreg"]["kl"] >= 0.0 and math.isfinite(r["wreg"]["kl"]) for r in runs["wide"]["records"][1::2])
    assert any(t.startswith("[plan] wreg closing step after 5 instances: steps=4 ") for t in runs["wide"]["lines"])
    assert any(t.startswith("[plan] wreg closing step after 5 instances: steps=1 ") for t in runs["tiny"]["lines"])
    # a trust region that stops at once is the one-step run, bit for bit (the KL's forward passes change nothing)
    key = lambda run: [(r["rewards"], r["loss"], r["grad"], r["kappa"], r["net"]) for r in run["records"]]  # noqa: E731
    assert key(runs["one"]) == key(runs["tiny"]) and _equal(runs["one"]["weights"], runs["tiny"]["weights"])
    assert not _equal(runs["one"]["weights"], runs["wide"]["weights"])  # the extra steps moved the policy
    # the extra steps read no reward and draw from no generator: as many evaluations, the same budgets
    assert runs["one"]["counts"]["reward"] == runs["wide"]["counts"]["reward"] == runs["tiny"]["counts"]["reward"]
    assert [(r["net"], r["kappa"], r["budget"]) for r in runs["one"]["records"]] == [
        (r["net"], r["kappa"], r["budget"]) for r in runs["wide"]["records"]]


def test_the_trust_regions_threshold_is_the_measured_kl(monkeypatch, tmp_path, v10_env):
    kls = {}
    for name, spec in (("wide", "vmpo:2:0.3:1000"),):
        _l, records, _b = _wreg_run(monkeypatch, tmp_path / name, spec, instances=2)
        rec = _its(records)[1]["wreg"]
        assert rec["steps"] == 2 and rec["kl"] > 0.0
        kls[name] = rec["kl"]
    kl = kls["wide"]
    for name, eps_kl, steps in (("below", kl * 0.999, 1), ("above", kl * 1.001, 2)):
        _l, records, _b = _wreg_run(monkeypatch, tmp_path / name, f"vmpo:2:0.3:{eps_kl!r}", instances=2)
        rec = _its(records)[1]["wreg"]
        assert rec["steps"] == steps and rec["kl"] == kl, name  # the same measure at the same point, stop or go


# ------------------------------------------------------------------ 5b. the extra steps' arithmetic on a fake policy


PSI_INIT = torch.tensor([0.3, -0.2])


class _FakePolicy(torch.nn.Module):
    """Two instances' means (3 groups each) and one instance's logits (2 rules) as parameters."""

    def __init__(self):
        super().__init__()
        self.mu = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(3)), torch.nn.Parameter(torch.zeros(3))])
        self.psi = torch.nn.Parameter(PSI_INIT.clone())

    def forward(self, state, token_mask, token_k, n_groups):
        return self.mu[state]

    def menu_logits(self, state, x_net):
        return self.psi


def _fake_batch():
    instances = [types.SimpleNamespace(state_at=lambda kappa, budget, _i=i: _i, token_mask=None, token_k=None,
                                       n_groups=3) for i in range(2)]
    z0 = torch.tensor([[0.2, -0.1, 0.4], [1.0, 0.5, -0.3], [-0.2, 0.1, 0.0], [0.3, 0.3, -0.6]])
    z1 = torch.tensor([[0.5, 0.2, -0.4], [0.1, -0.7, 0.2], [0.0, 0.0, 0.3], [-0.5, 0.4, 0.1]])
    u1 = torch.tensor([[0.3, -0.2], [1.5, 0.5], [-0.4, 0.6], [0.0, 0.0]])
    w0, w1 = torch.tensor([0.7, 0.3, 0.0, 0.0]), torch.tensor([0.5, 0.0, 0.5, 0.0])
    mu0 = [torch.tensor([0.1, -0.2, 0.3]), torch.tensor([0.0, 0.1, -0.1])]
    psi0 = torch.tensor([0.5, -0.5])
    batch = plan_trainer.WregBatch()
    batch.add(0, 0.5, "flops", z0, None, w0, 2.0, None, mu0[0], None, 0.0)
    batch.add(1, 0.5, "flops", z1, u1, w1, 2.0, [0.1, 0.2], mu0[1], psi0, 0.05)
    data = {"z": (z0, z1), "u1": u1, "w": (w0, w1), "mu0": mu0, "psi0": psi0}
    return instances, batch, data


def _expected_kl(data):
    """[sum_g (mu - mu0)^2 / (2 sigma^2) + sum_j (psi - psi0)^2 / (2 menu_sigma^2)] / D, averaged over the instances, at
    mu = 0 and psi = PSI_INIT (sigma = menu_sigma = 2)."""
    a = float((data["mu0"][0] ** 2).sum()) / 8.0 / 3
    b = (float((data["mu0"][1] ** 2).sum()) / 8.0 + float(((PSI_INIT - data["psi0"]) ** 2).sum()) / 8.0) / 5
    return (a + b) / 2.0


def test_an_extra_step_is_one_sgd_step_on_the_summed_weighted_losses_and_the_kl_is_per_dimension():
    instances, batch, data = _fake_batch()
    policy, cfg, menu = _FakePolicy(), types.SimpleNamespace(batch=2), {"sigma": 2.0}
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
    steps, kl = plan_trainer.wreg_extra_steps(policy, optimizer, instances, batch, {"steps": 2, "eps_kl": 1.0}, cfg, menu)
    assert steps == 2 and kl == pytest.approx(_expected_kl(data), rel=1e-6)
    # the loss' gradient by hand: d/d mu of -(sum_k w_k log N(z_k; mu, s^2)) / BATCH = -sum_k w_k (z_k - mu) / s^2 / BATCH
    g_mu0 = -(data["w"][0][:, None] * data["z"][0]).sum(0) / 4.0 / 2
    g_mu1 = -(data["w"][1][:, None] * data["z"][1]).sum(0) / 4.0 / 2
    leaf = PSI_INIT.clone().requires_grad_()
    ent = torch.autograd.grad(plan_agent.menu_entropy(leaf), leaf)[0]
    g_psi = -(data["w"][1][:, None] * (data["u1"] - PSI_INIT)).sum(0) / 4.0 / 2 - 0.05 * ent / 2
    norm = math.sqrt(sum(float((g ** 2).sum()) for g in (g_mu0, g_mu1, g_psi)))
    assert norm < 1.0  # the clip at 1.0 does not bite here
    assert torch.allclose(policy.mu[0].detach(), -0.1 * g_mu0, atol=1e-7)
    assert torch.allclose(policy.mu[1].detach(), -0.1 * g_mu1, atol=1e-7)
    assert torch.allclose(policy.psi.detach(), PSI_INIT - 0.1 * g_psi, atol=1e-7)
    assert float(ent.abs().sum()) > 0 and float(g_psi.abs().sum()) > 0


def test_the_extra_steps_stop_when_the_kl_passes_the_threshold_and_take_all_e_when_it_never_does():
    instances, batch, data = _fake_batch()
    policy, cfg, menu = _FakePolicy(), types.SimpleNamespace(batch=2), {"sigma": 2.0}
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
    kl0, before = _expected_kl(data), [p.detach().clone() for p in policy.parameters()]
    steps, kl = plan_trainer.wreg_extra_steps(policy, optimizer, instances, batch, {"steps": 5, "eps_kl": kl0 * 0.9},
                                              cfg, menu)
    assert steps == 1 and kl == pytest.approx(kl0, rel=1e-6)
    assert all(torch.equal(p.detach(), b) for p, b in zip(policy.parameters(), before))  # no step was taken
    steps, kl = plan_trainer.wreg_extra_steps(policy, optimizer, instances, batch, {"steps": 3, "eps_kl": 1e9}, cfg, menu)
    assert steps == 3 and kl > 0.0 and not all(torch.equal(p.detach(), b) for p, b in zip(policy.parameters(), before))
    assert plan_trainer.wreg_extra_steps(policy, optimizer, instances, plan_trainer.WregBatch(),
                                         {"steps": 4, "eps_kl": 1.0}, cfg, menu) == (1, 0.0)
    assert plan_trainer.wreg_extra_steps(policy, optimizer, instances, batch, {"steps": 1, "eps_kl": 0.0}, cfg,
                                         menu) == (1, 0.0)


# ------------------------------------------------------------------ 6. the menu line


def test_on_the_menu_line_the_logits_term_and_the_entropy_bonus_are_in_the_loss(monkeypatch, tmp_path, v10_env):
    off = _spied_job(monkeypatch, tmp_path / "off", "top1:1:0:0", "menu")
    on = _spied_job(monkeypatch, tmp_path / "on", "top1:1:0:0", "menu", SPECTRA_PLAN_MENU_ENT="0.05")
    assert len(off["ents"]) == 0 and len(on["ents"]) == 1 and len(on["hands"]) == 2  # scores' and logits' densities
    params = list(on["box"][0].parameters())
    names = [n for n, _ in on["box"][0].named_parameters()]
    # the same draws and the same start: the gradients differ by exactly -beta_t * d entropy / BATCH, beta_t = 0.05 at it 0
    want = [0.0 if g is None else -0.05 * g for g in on["ents"][0]]
    diff = 0
    for i, p in enumerate(params):
        a = torch.zeros_like(p) if on["snaps"][0][i] is None else on["snaps"][0][i]
        b = torch.zeros_like(p) if off["snaps"][0][i] is None else off["snaps"][0][i]
        assert torch.allclose(a - b, want[i] if torch.is_tensor(want[i]) else torch.zeros_like(p), atol=1e-6), names[i]
        diff += float((a - b).abs().sum())
    assert diff > 0
    assert _its(on["records"])[0]["menu_entropy"] > 0 and "menu_entropy" not in _its(off["records"])[0]
    head = on["snaps"][0][names.index("menu_head.weight")]
    assert head is not None and float(head.abs().sum()) > 0


# ------------------------------------------------------------------ 7. resume


def _resume_knobs(line, **more):
    return {**LINE_FLAGS[line], "SPECTRA_PLAN_BUDGET": "flops", "SPECTRA_PLAN_PROXY": "cut", "SPECTRA_PLAN_STATE": "1",
            "SPECTRA_PLAN_EMA": "0.9", "SPECTRA_PLAN_LR_SCHEDULE": "cosine", "SPECTRA_PLAN_WREG": "vmpo:3:0.3:1000",
            **more}


@pytest.mark.parametrize("line", ["residual", "menu"])
def test_a_run_stopped_at_a_batch_boundary_and_resumed_is_the_uninterrupted_run(monkeypatch, tmp_path, v10_env, line):
    knobs = _resume_knobs(line)
    fresh = lambda: _menu_instance("synthetic")  # noqa: E731  (a new instance per job: a first use draws from the global generators)
    _clear(monkeypatch)
    _l, full_records = _job(monkeypatch, tmp_path / "full", fresh(), **knobs)
    _clear(monkeypatch)
    a_lines, a_records = _job(monkeypatch, tmp_path / "a", fresh(), SPECTRA_PLAN_MAX_MINUTES="1e-9", **knobs)
    assert "[plan] MAX_MINUTES=1e-09 reached after 2 instances" in a_lines
    state = tmp_path / "a" / "trainer_state.pt"
    kept = plan_agent.read_blob(str(state))
    assert kept["done"] == 2 and kept["av2"]["wreg"] == {"entries": []} and kept["av2"]["ema"]["updates"] == 1
    assert kept["meta"]["wreg"] == "vmpo:3:0.3:1000"
    _clear(monkeypatch)
    b_lines, b_records = _job(monkeypatch, tmp_path / "b", fresh(), SPECTRA_PLAN_RESUME=str(state), **knobs)
    assert f"[plan] resumed from {state} at 2 instances" in b_lines
    assert _steps(a_records) + _steps(b_records) == _steps(full_records)
    assert all(r["wreg"]["steps"] == 3 for r in _steps(full_records) if "steps" in r["wreg"])
    for name in ("policy_latest.pt", "policy_ema_latest.pt", "policy_ema_it00006.pt"):
        assert _equal(_weights(tmp_path / "b" / name), _weights(tmp_path / "full" / name)), name
    sb = plan_agent.read_blob(str(tmp_path / "b" / "trainer_state.pt"))
    sf = plan_agent.read_blob(str(tmp_path / "full" / "trainer_state.pt"))
    assert _equal(sb["av2"], sf["av2"]) and _equal(sb["optimizer"], sf["optimizer"]) and _equal(sb["rng"], sf["rng"])
    assert not _equal(_weights(tmp_path / "a" / "policy_latest.pt"), _weights(tmp_path / "full" / "policy_latest.pt"))


@pytest.mark.parametrize("line", ["residual", "menu"])
def test_a_mid_batch_state_and_a_closing_state_resume_with_their_stored_instances(monkeypatch, tmp_path, v10_env, line):
    """BATCH 4, a state every 3 instances: the state at 3 is three instances into a batch (their draws and weights are
    in the state), the one at 6 is two into one (the closing step, extra steps included, is re-finished on resume)."""
    knobs = _resume_knobs(line, SPECTRA_PLAN_BATCH="4", SPECTRA_PLAN_SAVE_EVERY="3")
    fresh = lambda: _menu_instance("synthetic")  # noqa: E731
    _keep_states(monkeypatch)
    _clear(monkeypatch)
    _l, full_records = _job(monkeypatch, tmp_path / "full", fresh(), **knobs)
    full = _weights(tmp_path / "full" / "policy_latest.pt")
    sf = plan_agent.read_blob(str(tmp_path / "full" / "trainer_state.pt"))
    mid = tmp_path / "full" / "trainer_state_it00003.pt"
    kept = plan_agent.read_blob(str(mid))
    entries = kept["av2"]["wreg"]["entries"]
    assert kept["done"] == 3 and len(entries) == 3 and all(len(e) == 11 for e in entries)
    assert all(e[3].device.type == "cpu" and abs(float(e[5].sum()) - 1.0) < 1e-6 for e in entries)
    assert (entries[0][4] is None) == (line != "menu") and (entries[0][7] is None) == (line != "menu")
    _clear(monkeypatch)
    b_lines, b_records = _job(monkeypatch, tmp_path / "b", fresh(), SPECTRA_PLAN_RESUME=str(mid), **knobs)
    assert f"[plan] resumed from {mid} at 3 instances, 3 of 4 into a batch" in b_lines
    assert _steps(b_records) == _steps(full_records)[3:]
    assert _equal(_weights(tmp_path / "b" / "policy_latest.pt"), full)
    assert _equal(plan_agent.read_blob(str(tmp_path / "b" / "trainer_state.pt"))["av2"], sf["av2"])
    assert len(sf["av2"]["wreg"]["entries"]) == 2  # the final state precedes the closing step, which a resume re-finishes
    closing = tmp_path / "full" / "trainer_state_it00006.pt"
    assert len(plan_agent.read_blob(str(closing))["av2"]["wreg"]["entries"]) == 2
    _clear(monkeypatch)
    c_lines, c_records = _job(monkeypatch, tmp_path / "c", fresh(), SPECTRA_PLAN_RESUME=str(closing), **knobs)
    assert _line_its(c_lines) == [] and _steps(c_records) == []
    assert _equal(_weights(tmp_path / "c" / "policy_latest.pt"), full)
    assert _equal(plan_agent.read_blob(str(tmp_path / "c" / "trainer_state.pt"))["av2"], sf["av2"])


def test_a_one_step_run_keeps_nothing_in_the_batch(monkeypatch, tmp_path, v10_env):
    knobs = _resume_knobs("residual", SPECTRA_PLAN_BATCH="4", SPECTRA_PLAN_SAVE_EVERY="3", SPECTRA_PLAN_WREG="vmpo:1:0.3:0")
    _keep_states(monkeypatch)
    _clear(monkeypatch)
    _job(monkeypatch, tmp_path, _menu_instance("synthetic"), **knobs)
    assert plan_agent.read_blob(str(tmp_path / "trainer_state_it00003.pt"))["av2"]["wreg"] == {"entries": []}


def test_a_chained_job_under_another_spec_or_without_the_flag_is_refused(monkeypatch, tmp_path, v10_env):
    knobs = _resume_knobs("residual")
    inst = _menu_instance("synthetic")
    _clear(monkeypatch)
    _job(monkeypatch, tmp_path / "a", inst, SPECTRA_PLAN_MAX_MINUTES="1e-9", **knobs)
    state = str(tmp_path / "a" / "trainer_state.pt")
    _clear(monkeypatch)
    with pytest.raises(ValueError, match=r"wreg='vmpo:3:0.3:1000' \(here 'vmpo:3:0.3:500'\)"):
        _job(monkeypatch, tmp_path / "c", inst, SPECTRA_PLAN_RESUME=state, **{**knobs, "SPECTRA_PLAN_WREG": "vmpo:3:0.3:500"})
    _clear(monkeypatch)
    with pytest.raises(ValueError, match=r"wreg='vmpo:3:0.3:1000' \(here 'top1:1:0:0'\)"):
        _job(monkeypatch, tmp_path / "c2", inst, SPECTRA_PLAN_RESUME=state, **{**knobs, "SPECTRA_PLAN_WREG": "top1:1:0:0"})
    _clear(monkeypatch)
    plain = {key: value for key, value in knobs.items() if key != "SPECTRA_PLAN_WREG"}
    with pytest.raises(ValueError, match=r"wreg='vmpo:3:0.3:1000' \(here None\)"):
        _job(monkeypatch, tmp_path / "d", inst, SPECTRA_PLAN_RESUME=state, **plain)
    _clear(monkeypatch)
    _job(monkeypatch, tmp_path / "e", inst, SPECTRA_PLAN_MAX_MINUTES="1e-9", **plain)  # a state written without WREG
    _clear(monkeypatch)
    with pytest.raises(ValueError, match=r"wreg=None \(here 'vmpo:3:0.3:1000'\)"):
        _job(monkeypatch, tmp_path / "f", inst, SPECTRA_PLAN_RESUME=str(tmp_path / "e" / "trainer_state.pt"), **knobs)


# ------------------------------------------------------------------ 8. the meta and the settings line


@pytest.mark.parametrize("line", ["direct", "residual", "menu"])
def test_the_meta_and_the_trainer_line_carry_the_spec_when_set(monkeypatch, tmp_path, v10_env, line):
    lines, records, blob = _wreg_run(monkeypatch, tmp_path / "on", " VMPO:2:0.3:0.5 ", line, SPECTRA_PLAN_STATE="1")
    assert blob["wreg"] == "vmpo:2:0.3:0.5" and lines[0].startswith("[plan] trainer ") and lines[0].endswith(" wreg=vmpo:2:0.3:0.5")
    state = plan_agent.read_blob(str(tmp_path / "on" / "trainer_state.pt"))
    assert state["meta"]["wreg"] == "vmpo:2:0.3:0.5"
    assert all("wreg" in r and set(r["wreg"]) >= {"eta", "ess"} for r in _its(records))
    _l, _r, off = _go(monkeypatch, tmp_path / "off", _menu_instance(), instances=4, **LINE_FLAGS[line])
    assert "wreg" not in off
    assert {k for k in blob if k != "wreg"} == set(off)  # the meta differs by that one key
