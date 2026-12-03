"""
DEPTH (1 Dec 2026; every flag default off): whole residual blocks are removed before the width rule plans.

Every plan so far only narrows channel groups, and the width floor forbids taking a block's inner group to zero. This
module removes blocks. The agent-free screen it serves is "the strongest rule alone" against "remove the least
important blocks, then the same rule plans the widths of what remains to the same total FLOPs"
(``docs/paper/lit/LIT_DEPTH_VS_WIDTH_1DEC.md``).

* ``removable_blocks(model)``: the blocks that may go, found structurally. A block is removable iff it is a residual
  block with an identity shortcut: same input and output shape, and with every parameter inside it at zero it is the
  identity. That admits the identity-shortcut blocks of the thin ResNets, of the akamaster ResNets and of MobileNetV2
  (``use_res_connect``). It refuses a stage-entry block (a projection or akamaster's zero-pad shortcut changes the
  shape, and a zeroed projection passes nothing), a VGG layer and a DenseNet layer (a concatenation widens its input).
* ``remove_blocks(model, names)``: a copy of the network with each named block replaced by ``nn.Identity()``.
* ``lesion_scores``: a block's importance, the rise of the calibration loss when that block alone is removed, with
  the BatchNorm statistics re-estimated first under ``SPECTRA_SENS_BN_RECAL`` as the rules' own measurement does.
* ``apply(env, walk_target, budget)``: the step ``alloc_walk._state`` runs once per network, before its plan.

Flags (read here; ``enabled`` is all ``alloc_walk`` asks when they are unset):

* ``SPECTRA_DEPTH_SHARE=<s>``, a float in [0, 1); unset or 0 is off. With F0 the origin's FLOPs and T the walk's
  FLOPs target, D = F0 (1 - T) is to be removed. Blocks go in increasing score order while the FLOPs they remove stay
  at or under s D; a block that would overshoot is skipped and the next one is tried.
* ``SPECTRA_DEPTH_SCORE=lesion``: the score that orders the blocks under the share. ``shallow`` (DCONF, 3 Dec 2026,
  queue row DCONF; ledger §490) orders them by position instead, shallowest first (WBLK's S order); the lesion scores
  are still computed and recorded, so the record and the log lines are those of a lesion run but for the order taken.
* ``SPECTRA_DEPTH_BLOCKS=<JSON list of block names>``: remove exactly these blocks, with no score and no share (a
  replay, or a later agent's choice). Refused together with ``SPECTRA_DEPTH_SHARE``.

Both need ``SPECTRA_ALLOC_BUDGET=flops`` and are read by the alloc walk only (``SPECTRA_EVAL_POLICY=alloc``).

The batch-norm offset. A removed branch ends in a BatchNorm, so over the data it added a constant per channel (the
BatchNorm's bias) besides the part that varies. Removal here drops both: the block becomes the identity and nothing
is folded into the next layer. In the ResNets no exact fold exists: the sum passes a ReLU, so the offset is not
additive after it; the next 3x3 convolution is zero-padded, so a constant input does not give a constant output at
the border; and the stream feeds every later block of the stage, not one layer. In MobileNetV2 (no ReLU after the
sum, 1x1 readers) the constant could be folded exactly into the running means of the BatchNorms that follow the
stream's readers, but that only changes what an eval-mode read sees before those statistics are estimated again, so
one rule serves every family. What makes up for the dropped offset is what follows the cut: the score is read on the
network exactly as removal leaves it (with its BatchNorm statistics re-estimated when the rule's measurement
re-estimates them), the rule measures the reduced network the same way, and the final fine-tune normalises by batch
statistics and re-learns the stream's level.

A basic block computes relu(x + branch(x)) on an input that is itself the output of a ReLU, so with the branch gone
the block is exactly the identity on every input it sees; MobileNetV2's block is x + branch(x), with no ReLU.
"""

from __future__ import annotations

import copy
import json
import math
import os
import time

import torch
from torch import nn

import src.group_sensitivity as group_sensitivity
import src.utils as utils

SCORES = ("lesion", "shallow")


# ------------------------------------------------------------------ flags


def share() -> float:
    """``SPECTRA_DEPTH_SHARE`` (unset or 0: off): the share of the FLOPs to remove that whole blocks may take, a float
    in [0, 1)."""
    raw = os.environ.get("SPECTRA_DEPTH_SHARE", "").strip()
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"SPECTRA_DEPTH_SHARE={raw!r}: expected a float in [0, 1)") from None
    if not 0.0 <= value < 1.0:
        raise ValueError(f"SPECTRA_DEPTH_SHARE={raw!r}: expected a float in [0, 1)")
    return value


def listed():
    """``SPECTRA_DEPTH_BLOCKS`` (unset: None): the blocks to remove, a JSON list of module names without repeats (an
    empty list removes nothing)."""
    raw = os.environ.get("SPECTRA_DEPTH_BLOCKS", "").strip()
    if not raw:
        return None
    try:
        names = json.loads(raw)
    except ValueError:
        raise ValueError(f"SPECTRA_DEPTH_BLOCKS={raw!r}: expected a JSON list of block names") from None
    if not isinstance(names, list) or not all(isinstance(name, str) and name for name in names):
        raise ValueError(f"SPECTRA_DEPTH_BLOCKS={raw!r}: expected a JSON list of block names")
    if len(set(names)) != len(names):
        raise ValueError(f"SPECTRA_DEPTH_BLOCKS={raw!r}: a block is named twice")
    return names


def score_kind() -> str:
    """``SPECTRA_DEPTH_SCORE`` (lesion): how ``SPECTRA_DEPTH_SHARE`` ranks the removable blocks; ``shallow`` takes them
    in the network's order, shallowest first, and still records each block's lesion score."""
    name = os.environ.get("SPECTRA_DEPTH_SCORE", "").strip().lower() or "lesion"
    if name not in SCORES:
        raise ValueError(f"SPECTRA_DEPTH_SCORE={name!r}: expected one of {SCORES}")
    return name


def enabled() -> bool:
    """True when ``SPECTRA_DEPTH_SHARE`` is above 0 or ``SPECTRA_DEPTH_BLOCKS`` is set; both together are refused."""
    s, names = share(), listed()
    if s > 0.0 and names is not None:
        raise ValueError("SPECTRA_DEPTH_SHARE and SPECTRA_DEPTH_BLOCKS are both set: the share picks the blocks by "
                         "score, the list names them; set one")
    return s > 0.0 or names is not None


# ------------------------------------------------------------------ detection and removal


def _probe_shape(model):
    """The first per-sample input shape of ``group_sensitivity.PROBE_SPATIAL`` that ``model`` runs on (with the first
    convolution's input channels), or None."""
    device = next(model.parameters()).device
    channels = next((int(m.in_channels) for m in model.modules() if isinstance(m, nn.Conv2d)), 3)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for spatial in group_sensitivity.PROBE_SPATIAL:
                try:
                    model(torch.zeros(1, channels, spatial, spatial, device=device))
                except Exception:  # noqa: BLE001 - the next size, as dummy_forward_ok does
                    continue
                return (channels, spatial, spatial)
    finally:
        model.train(was_training)
    return None


def _identity_when_zeroed(module, shape, device) -> bool:
    """A copy of ``module`` with every parameter at zero (and its BatchNorm statistics reset) returns its input: a
    fixed positive tensor of ``shape``, on which a trailing ReLU is the identity too. So everything the module learned
    sits in a branch that is added to an identity shortcut. A projection shortcut, once zeroed, passes nothing."""
    twin = copy.deepcopy(module)
    x = (0.1 + 0.9 * torch.rand(shape, generator=torch.Generator().manual_seed(0))).to(device)
    with torch.no_grad():
        for param in twin.parameters():
            param.zero_()
        for part in twin.modules():
            if hasattr(part, "reset_running_stats"):
                part.reset_running_stats()
        try:
            out = twin.eval()(x.clone())
        except Exception:  # noqa: BLE001 - a module that cannot be checked is not removable
            return False
    return torch.is_tensor(out) and out.shape == x.shape and bool(torch.equal(out, x))


def removable_blocks(model, input_shape=None) -> list:
    """
    The residual blocks of ``model`` that can be removed, in the order the network runs them: ``[{"name", "type",
    "channels", "params", "flops"}]``, with the block's module name and class, the channels of its input, and the
    parameters and MACs it holds (``utils.per_module_macs`` at ``input_shape``, one sample; without a shape, at the
    first probe size the model runs on). Empty when there is none (VGG, DenseNet).

    A module is listed when all of this holds. It has children and holds a Conv2d or a Linear. One probe pass calls
    it exactly once, with one tensor, and its output has the input's shape (so no stride and no change of channels).
    ``_identity_when_zeroed`` passes (an identity shortcut: no projection, no zero-padding). And no module inside it
    passes the same test: a stage made only of such blocks is itself the identity when zeroed, and its blocks are
    what is listed. Nothing is decided by a module's name. ``model`` is not changed and no RNG is drawn.
    """
    shape = tuple(input_shape) if input_shape is not None else _probe_shape(model)
    if shape is None:
        return []
    device = next(model.parameters()).device
    seen, handles = {}, []

    def watch(name):
        def hook(_module, inputs, output):
            calls = seen[name][0] + 1 if name in seen else 1
            single = len(inputs) == 1 and torch.is_tensor(inputs[0]) and torch.is_tensor(output)
            seen[name] = (calls, tuple(inputs[0].shape) if single else None, tuple(output.shape) if single else None)
        return hook

    candidates = {name: module for name, module in model.named_modules()
                  if name and next(module.children(), None) is not None
                  and any(isinstance(part, (nn.Conv2d, nn.Linear)) for part in module.modules())}
    for name, module in candidates.items():
        handles.append(module.register_forward_hook(watch(name)))
    try:
        macs = utils.per_module_macs(model, shape)  # one pass: every module's MACs, and each candidate's shapes
    finally:
        for handle in handles:
            handle.remove()
    passing = [name for name, (calls, shape_in, shape_out) in seen.items()  # in the order the pass ran them
               if calls == 1 and shape_in is not None and shape_in == shape_out
               and _identity_when_zeroed(candidates[name], shape_in, device)]
    blocks = []
    for name in passing:
        if any(other.startswith(name + ".") for other in passing):
            continue
        module = candidates[name]
        blocks.append({"name": name, "type": type(module).__name__, "channels": int(seen[name][1][1]),
                       "params": int(sum(p.numel() for p in module.parameters())),
                       "flops": float(sum(macs.get(id(part), 0) for part in module.modules()))})
    return blocks


def remove_blocks(model, names, check=True):
    """
    A deep copy of ``model`` with every block in ``names`` replaced by ``nn.Identity()``; ``model`` is untouched.

    The copy is an ordinary module of the same class: the other modules keep their names, so a widths table and a
    state dict name them as before, and the removed blocks' parameters and buffers are gone from its state dict. An
    ``nn.Identity`` holds nothing and counts no MACs, the channel-group tracer passes its input's width through, and
    it is a leaf of ``ModelWithRows`` that opens no row. The removed branch's batch-norm offset is dropped, not folded
    (module docstring).

    ``check`` (default on) refuses a name that is not one of ``removable_blocks(model)``: a block with a projection
    or a zero-pad shortcut, a stage, a layer. With it off the caller has checked.
    """
    names = list(names)
    if check and names:
        known = [block["name"] for block in removable_blocks(model)]
        bad = [name for name in names if name not in known]
        if bad:
            raise ValueError(f"{bad[0]!r} is not a removable block of {type(model).__name__} (identity-shortcut "
                             f"residual blocks only: {known})")
    reduced = copy.deepcopy(model)
    for name in names:
        parent_name, _, child = name.rpartition(".")
        parent = reduced.get_submodule(parent_name)
        if child not in parent._modules:
            raise KeyError(f"{type(model).__name__} has no module {name!r}")
        setattr(parent, child, nn.Identity().train(parent._modules[child].training))
    return reduced


# ------------------------------------------------------------------ importance and choice


def lesion_scores(model, names, batches):
    """
    ``({name: loss rise}, base loss)``: the mean cross-entropy over ``batches`` (``group_sensitivity.calib_loss``)
    of ``model`` with that block alone removed, less the loss of ``model``. Lower is less important.

    ``SPECTRA_SENS_BN_RECAL=N`` (``group_sensitivity.sens_bn_recal``, the rule's measurement): the base loss is read
    on a copy of ``model`` and each lesion's loss on the lesioned copy after their BatchNorm statistics are
    re-estimated over ``N`` of ``batches``, exactly as ``group_sensitivity.group_sensitivity`` reads its probes.
    ``model`` itself is untouched.
    """
    recal = group_sensitivity.sens_bn_recal()

    def loss_of(net):
        if recal > 0:
            import src.recovery_edits as recovery_edits
            recovery_edits.recalibrate_batchnorm(net, batches, next(net.parameters()).device, n_batches=recal)
        return group_sensitivity.calib_loss(net, batches)

    base = loss_of(copy.deepcopy(model)) if recal > 0 else group_sensitivity.calib_loss(model, batches)
    return {name: loss_of(remove_blocks(model, [name], check=False)) - base for name in names}, base


def _rank(score) -> float:
    """A score as a sort key: a missing or a non-finite one (a lesion that breaks the network) ranks last."""
    return float(score) if score is not None and math.isfinite(float(score)) else float("inf")


def pick_blocks(blocks, scores, allowance) -> list:
    """
    The names of ``blocks`` (``removable_blocks``) to remove: taken in increasing order of ``scores`` (ties in the
    network's order) while the MACs they remove together stay at or under ``allowance``. A block that would overshoot
    is skipped and the next one is tried.
    """
    picked, removed = [], 0.0
    for i in sorted(range(len(blocks)), key=lambda k: (_rank(scores[blocks[k]["name"]]), k)):
        if removed + blocks[i]["flops"] <= float(allowance) * (1.0 + 1e-9):
            picked.append(blocks[i]["name"])
            removed += blocks[i]["flops"]
    return picked


# ------------------------------------------------------------------ the step of alloc_walk._state


def apply(env, walk_target, budget="flops") -> dict:
    """
    The DEPTH step, run by ``alloc_walk._state`` once per network before its plan: whole blocks are removed from
    ``env.current_model`` and the record of what was done is returned.

    With F0 the origin's FLOPs and ``walk_target`` = T the kept FLOPs the walk heads for, D = F0 (1 - T) is to be
    removed. Under ``SPECTRA_DEPTH_SHARE=s`` every removable block is scored (``lesion_scores`` on the calibration
    batches the rules draw, ``group_sensitivity.calibration_batches``) and ``pick_blocks`` removes them in score order
    within s D. Under ``SPECTRA_DEPTH_BLOCKS`` the listed blocks are removed; each must be removable, and together
    they must leave more than T F0, or nothing would be left for the width rule.

    The env then holds the reduced network: ``current_model`` is replaced and the size probes of the old one are
    dropped. Its origin is not touched: ``original_params``, ``original_flops`` (set here when ``reset`` left it for
    later), the origin's accuracies and the KD teacher stay the unreduced network's. So the walk, the landing, the
    size points and the final fine-tune see the reduced network, and every ratio the env reports is still a share of
    the origin. The caller divides its targets by ``record["kept"]`` (the FLOPs left after the blocks, over F0): the
    kind measures and plans the reduced network, the walk target becomes T F0 / F(reduced) there and the plan target
    (the walk target less the undershoot) is divided the same way, so the final network keeps T F0.
    The per-layer sensitivity channels of the state (``SPECTRA_STATE_SENS``), measured on the origin at reset, are
    measured again on the reduced network, whose layers are others.

    The global RNG is put back before returning: the plan, the walk and the fine-tune that follow draw as they would
    without this step, and a replay through ``SPECTRA_DEPTH_BLOCKS`` draws as the scored run did. A loader whose order
    comes from the global RNG therefore hands the kind's own measurement the batches the blocks were scored on. (A
    DataLoader with persistent workers keeps its own state; ``alloc_walk.fallback_plan`` has the same caveat.)

    A network with no removable block, or a share too small for any, is left as it is, with a line: the flag is a
    no-op there. A params budget is refused.

    The record (JSON-safe; it goes into the ``alloc_plan`` event and the ``SPECTRA_EVAL_SAVE_WIDTHS`` meta): ``mode``
    (share or blocks), ``share``, ``score``, ``bn_recal``, ``blocks`` (the removed, in the order taken),
    ``removable`` (``removable_blocks``' entries, each with its ``score``), ``base_loss``, ``flops0`` and ``flops``
    (MACs before and after), ``removed`` and ``allowance`` (the MACs removed, and s D), ``kept`` and ``params_kept``
    (the reduced network's shares of the origin), ``walk_target`` and ``seconds``. ``_state`` adds ``target``, the
    rescaled plan target.
    """
    from src import alloc_walk  # the RNG snapshot; imported here because alloc_walk imports this module
    if budget != "flops":
        raise ValueError("SPECTRA_DEPTH_SHARE / SPECTRA_DEPTH_BLOCKS need SPECTRA_ALLOC_BUDGET=flops: blocks are "
                         "removed against the FLOPs to remove, and a params budget is not supported yet")
    s, names = share(), listed()
    net = os.path.basename(str(env.selected_net_path))
    walk_target = float(walk_target)
    started = time.perf_counter()
    rng = alloc_walk.rng_snapshot()
    try:
        device = env.conf.device
        model = env.current_model.to(device)
        shape = env._input_shape()
        flops0, params0 = float(utils.calc_flops(model, shape)), int(utils.calc_num_parameters(model))
        origin_flops = getattr(env, "original_flops", None)
        if origin_flops and abs(flops0 - float(origin_flops)) > 1e-6 * float(origin_flops):
            raise RuntimeError(f"{net}: blocks are removed from the origin, and the env's network is already cut "
                               f"({flops0:.6g} MACs against the origin's {float(origin_flops):.6g})")
        blocks = removable_blocks(model, shape)
        known = {block["name"]: block for block in blocks}
        scores, base, kind, recal, allowance = {}, None, None, None, None
        if names is None:
            kind, recal = score_kind(), int(group_sensitivity.sens_bn_recal())
            allowance = s * flops0 * (1.0 - walk_target)
            picked = []
            if blocks:
                batches = group_sensitivity.calibration_batches(env.train_loader, group_sensitivity.CALIB_BATCHES,
                                                                device)
                scores, base = lesion_scores(model, list(known), batches)
                del batches
                order = scores if kind == "lesion" else {block["name"]: float(i) for i, block in enumerate(blocks)}
                picked = pick_blocks(blocks, order, allowance)
        else:
            bad = [name for name in names if name not in known]
            if bad:
                raise ValueError(f"SPECTRA_DEPTH_BLOCKS: {bad[0]!r} is not a removable block of {net} "
                                 f"(identity-shortcut residual blocks only: {list(known)})")
            picked = list(names)
        flops1, params1 = flops0, params0
        if picked:
            reduced = remove_blocks(model, picked, check=False)
            flops1, params1 = float(utils.calc_flops(reduced, shape)), int(utils.calc_num_parameters(reduced))
            told = sum(known[name]["flops"] for name in picked)
            if abs((flops0 - flops1) - told) > 1e-6 * flops0:
                raise RuntimeError(f"{net}: the removed blocks hold {told:.6g} MACs and the network lost "
                                   f"{flops0 - flops1:.6g}; a block shares layers with the rest of the network")
            if flops1 <= walk_target * flops0:
                raise ValueError(f"SPECTRA_DEPTH_BLOCKS: the listed blocks alone leave x{flops1 / flops0:.4f} of "
                                 f"{net}'s FLOPs, at or under the walk target x{walk_target:.4f}; nothing is left "
                                 f"for the width rule")
            if not origin_flops:
                env.original_flops = flops0  # flops_ratio would otherwise take the reduced network as its origin
            env.current_model = reduced
            env._ratio_cache = {}
            env._val_memo = None
            if getattr(env, "_layer_sens", None) is not None:  # SPECTRA_STATE_SENS: the reduced network's layers
                again = group_sensitivity.calibration_batches(env.train_loader, group_sensitivity.CALIB_BATCHES,
                                                              device)
                env._layer_sens, _summary = group_sensitivity.layer_features(reduced, again, shape)
                del again
    finally:
        alloc_walk.rng_restore(rng)
    record = {"mode": "share" if names is None else "blocks", "share": s if names is None else None, "score": kind,
              "bn_recal": recal, "blocks": list(picked),
              "removable": [dict(block, score=_json(scores.get(block["name"]))) for block in blocks],
              "base_loss": _json(base), "flops0": flops0, "flops": flops1, "removed": flops0 - flops1,
              "allowance": allowance, "kept": flops1 / flops0, "params_kept": params1 / float(params0),
              "walk_target": walk_target, "seconds": time.perf_counter() - started}
    _report(net, record)
    return record


def reapply(env, record) -> bool:
    """``alloc_walk._state`` at a later call for a network whose plan it holds: when a ``reset`` has reloaded the
    origin since, the blocks of ``record`` are removed again, because the plan's rows are the reduced network's.
    True when it did so."""
    names = record.get("blocks") or []
    model = env.current_model
    if all(isinstance(model.get_submodule(name), nn.Identity) for name in names):
        return False
    if not getattr(env, "original_flops", None):
        env.original_flops = record["flops0"]
    env.current_model = remove_blocks(model, names, check=False)
    env._ratio_cache = {}
    env._val_memo = None
    return True


def _json(value):
    """A float for a record: None for a missing or a non-finite one (``inf`` and ``nan`` are not JSON)."""
    return float(value) if value is not None and math.isfinite(float(value)) else None


def _report(net, record) -> None:
    """``apply``'s lines: one summary and, under a share, one line per removable block in score order."""
    blocks, picked, flops0 = record["removable"], record["blocks"], record["flops0"]
    if not blocks:
        utils.print_flush(f"[alloc] depth {net}: no removable block (no residual block with an identity shortcut); "
                          f"the network is left as it is")
        return
    kinds = {}
    for block in blocks:
        kinds[block["type"]] = kinds.get(block["type"], 0) + 1
    found = ", ".join(f"{count} {kind}" for kind, count in sorted(kinds.items()))
    how = "SPECTRA_DEPTH_BLOCKS names the blocks"
    if record["mode"] == "share":
        how = (f"share {record['share']:g} of the FLOPs to remove allows x{record['allowance'] / flops0:.4f} of the "
               f"origin's FLOPs; {record['score']} scores"
               + (f" with BatchNorm re-estimated over {record['bn_recal']} batches" if record["bn_recal"] else "")
               + (f", base loss {record['base_loss']:.4f}" if record["base_loss"] is not None else ""))
    utils.print_flush(
        f"[alloc] depth {net}: {len(blocks)} removable blocks ({found}); {how}; removed {len(picked)}: {picked}; "
        f"they held x{record['removed'] / flops0:.4f} of the origin's FLOPs; the reduced network keeps FLOPs "
        f"x{record['kept']:.4f} and params x{record['params_kept']:.4f}; the walk target x{record['walk_target']:.4f} "
        f"of the origin is x{record['walk_target'] / record['kept']:.4f} of the reduced network"
        + ("; the ratios in the rule's own lines below are shares of the reduced network" if picked else
           "; the network is left as it is"))
    if record["mode"] != "share":
        return
    order = sorted(range(len(blocks)), key=lambda k: (_rank(blocks[k]["score"]), k))
    for block in (blocks[k] for k in order):
        utils.print_flush(
            f"[alloc] depth {net} block {block['name']} ({block['type']}, {block['channels']} channels): score "
            + (f"{block['score']:+.6f}" if block["score"] is not None else "not finite")
            + f", FLOPs x{block['flops'] / flops0:.4f} of the origin's: "
            + ("removed" if block["name"] in picked else "kept"))
