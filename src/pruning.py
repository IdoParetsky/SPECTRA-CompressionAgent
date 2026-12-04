"""
Structured pruning primitives for SPECTRA.

Two compression strategies live here:

``prune_group_structurally``
    Physically removes channels from every layer of a coupled dependency group (see
    src/channel_groups.py) and resizes the normalisations and consumers that read them.
    Only this path actually reduces parameters and FLOPs.

``mask_layer_filters``
    Zeroes the least important filters in place, leaving tensor shapes untouched. Used as a
    fallback wherever the dependency group cannot be resized -- a concatenation, an
    unrecognised module, or a model that cannot be symbolically traced. Masking keeps the
    network runnable but does not shrink it, so the reporting helpers count masked filters
    as removed.

Note on compounding: importance is always computed over the *currently alive* filters,
so applying rate ``r`` twice leaves ``r^2`` of the original width. ``torch.nn.utils.prune``
ranks all filters including previously zeroed ones, whose L1 norm is 0, so it re-selects
them first and the second pass removes almost nothing new.

Filter ranking (``SPECTRA_FILTER_IMPORTANCE``, default ``l1``)
    The DRL *agent* only chooses a compression *rate* for the current layer. Which channels
    die is an environment decision, shared by the learned policy and by the greedy/random
    baselines. That split follows SPA's group-level wrapping of any criterion
    (Wang, Rachwan, Günnemann, Charpentier, "Structurally Prune Anything", arXiv:2403.18955,
    2024) — not a per-model search, and not SPA's OBSPA Hessian (too slow for an RL step).

    ``l1``  Li, Kadav, Durdanovic, Samet, Graf, "Pruning Filters for Efficient ConvNets"
            (ICLR 2017 workshop; arXiv:1608.08710). Default; matches the frozen 10-net actors.
    ``l2``  Per-filter Frobenius / Euclidean norm (He, Kang, Dong, Fu, Yang,
            "Soft Filter Pruning for Accelerating Deep Convolutional Neural Networks",
            IJCAI 2018). Same interface, no extra data.
    ``svd`` Nuclear norm (sum of singular values) of each filter unfolded to (Cin × spatial).
            Weight-only score in the family of Pham, Zniyed, Nguyen, "Singular values-driven
            automated filter pruning", Neural Networks 192:107857, 2025
            (doi:10.1016/j.neunet.2025.107857). We take *only* the per-filter nuclear score,
            not SLIMING's combinatorial search over layer-wise rates — that search would
            replace SPECTRA's offline agent.
    ``fpgm`` He, Kang, Dong, Fu, Yang, "Filter Pruning via Geometric Median for Deep
            Convolutional Neural Networks Acceleration" (CVPR 2019). Survival score is the
            sum of L2 distances to other filters in the layer (far from the geometric median
            → keep). Weight-only; no extra data. Default stays ``l1`` so the frozen agents
            keep the ranking they were trained with.
    ``bn_scale`` Liu, Li, Shen, Huang, "Learning Efficient Convolutional Networks through
            Network Slimming" (ICCV 2017). Survival score is ``|γ|`` of the BatchNorm that
            immediately follows the conv. Falls back to L1 when there is no matching BN.
            Call ``bind_bn_scales(model)`` before ranking (NetworkEnv does this).
    ``random`` A control, not a criterion: a fresh uniform score u in (0, 1] per filter, 0 for a filter
            that is all zeros (so ``alive_filters`` is unchanged), drawn from one process-wide CPU
            generator seeded from ``SPECTRA_CUT_RANK_SEED``, else ``SPECTRA_SEED``, else 0
            (``reset_random_rank``). It keeps the widths a walk plays and randomises *which*
            channels survive. The eval allocation walk selects it per cut with ``SPECTRA_CUT_RANK=random``
            (``fortify.cut_rank``, ``alloc_walk.cut_ranking``); nothing else ranks by it unless
            ``SPECTRA_FILTER_IMPORTANCE=random`` is set on purpose.
    ``taylor`` First-order Taylor score of a filter's weights, ``|Σ w · ∂L/∂w|`` over train batches (Molchanov,
            Tyree, Karras, Aila, Kautz, ICLR 2017; Molchanov et al., CVPR 2019). Needs scores bound first
            (``bind_taylor_scores``).
    ``measured`` The rise of the mean calibration loss when one channel of a coupled group is zeroed where every
            consumer of the group reads it, nothing else changed and nothing re-trained: the single-channel
            ablation that Molchanov et al. (ICLR 2017) use as their oracle. One forward per channel and batch
            (``measured_scores_by_name``). It needs scores bound first and refuses to rank without them.
    ``redundancy`` How well the other channels of a coupled group predict a channel on the input of the first
            convolution that reads the whole group: greedy backward elimination on the Gram matrix of those
            channels over calibration train batches (``redundancy_scores_by_name``); the channel whose removal
            costs the least conditional variance goes first, so a copy of another channel goes before an
            independent one. It needs scores bound first and refuses to rank without them.

    The data criteria (``DATA_MODES``) are ranked by an evaluation's cuts under ``SPECTRA_CUT_IMPORTANCE``
    (``fortify.cut_importance``, default off): the scores are computed on calibration train batches, kept by module
    name (``data_scores``) and bound to the copy being cut (``bind_scores_by_name``). They are made strictly
    positive (``_positive_scores``), because a score of 0 means "this filter is already removed" to every
    selector here: a cut under any of them then leaves the widths an L1 cut leaves and differs only in which
    channels survive.

    Poplar / metaheuristic channel search, MLPruner, DAGP, flow-guided pruning, and
    activation spectral-entropy scores are *per-model* solvers (they need a new search or
    extra forwards on each CNN). They would replace SPECTRA rather than sit under it.
"""

from typing import Dict, Optional
import os
import time

import numpy as np
import torch
from torch import nn

import src.channel_groups as channel_groups
import src.distributed as ddp
import src.utils as utils

PRUNABLE_TYPES = (nn.Conv2d, nn.Linear)
NORM_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d)

# Re-exported so callers can unwrap replicas without importing the distributed helper
ddp_unwrap = ddp.unwrap


def layer_width(layer: nn.Module) -> int:
    """Number of output filters (Conv2d) or neurons (Linear)."""
    return layer.out_channels if isinstance(layer, nn.Conv2d) else layer.out_features


def normalize_importance_mode(raw) -> str:
    """Canonical ranking name; unknown values fall back to L1 so a typo cannot silent-skip prune."""
    raw = (raw or "l1").strip().lower()
    if raw in ("l2", "frobenius", "euclidean"):
        return "l2"
    if raw in ("svd", "nuclear", "spectral"):
        return "svd"
    if raw in ("fpgm", "geometric_median", "geometric-median"):
        return "fpgm"
    if raw in ("bn_scale", "bn-scale", "bn", "slimming", "network_slimming"):
        return "bn_scale"
    if raw in ("taylor", "taylor_fo", "first_order", "molchanov"):
        return "taylor"
    if raw == "random":
        return "random"
    if raw == "measured":
        return "measured"
    if raw == "redundancy":
        return "redundancy"
    return "l1"


IMPORTANCE_MODES = ("l1", "l2", "svd", "fpgm", "bn_scale", "taylor", "random", "measured", "redundancy")
# The criteria scored on data. A cut ranks by one of them only after its scores are bound: ``bind_taylor_scores`` for
# an action's ``taylor``, ``bind_scores_by_name`` for both under ``SPECTRA_CUT_IMPORTANCE``.
DATA_MODES = ("taylor", "measured", "redundancy")
# The data criteria whose score is one vector for a whole coupled group, shared by every producer and depthwise layer
# of it under its own module name (``group_importance`` returns that vector, not a vote per producer).
GROUPED_MODES = ("measured", "redundancy")


def strict_importance_mode(raw) -> str:
    """``normalize_importance_mode`` for a flag that must not fall back silently: an unrecognised name raises."""
    mode = normalize_importance_mode(raw)
    if mode == "l1" and (raw or "l1").strip().lower() != "l1":
        raise ValueError(f"unknown filter ranking {raw!r}: expected one of {IMPORTANCE_MODES}")
    return mode


_TAYLOR_SCORES: Dict[int, torch.Tensor] = {}


def bind_taylor_scores(model: nn.Module, loader, device=None, n_batches: int = 1,
                       loss_fn: Optional[nn.Module] = None) -> int:
    """
    First-order Taylor filter importance (Molchanov et al., ICLR 2017 / CVPR 2019 variant on
    weights): per output filter, ``|Σ_w w · ∂L/∂w|`` accumulated over ``n_batches`` mini-batches
    of ``loader`` — the first-order estimate of the loss change from removing that filter.

    Data-dependent, unlike L1/L2/SVD/FPGM/BN-scale; costs one forward+backward per bound batch.
    Call right before ranking with that criterion (``NetworkEnv.step`` does so when the chosen
    ranking is ``taylor``); scores are keyed by ``id(layer)`` and cleared on every call, so a
    resized model never reads stale scores. Returns the number of layers bound.
    """
    _TAYLOR_SCORES.clear()
    if model is None or loader is None:
        return 0
    model = ddp.unwrap(model)
    device = device or next(model.parameters()).device
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    was_training = model.training
    model.eval()  # BN uses running stats; gradients still flow to weights
    grads: Dict[int, torch.Tensor] = {}
    params = [(m, m.weight) for m in model.modules()
              if isinstance(m, PRUNABLE_TYPES) and getattr(m, "weight", None) is not None]
    for _, w in params:
        w.requires_grad_(True)
    seen = 0
    try:
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if y.dim() > 1 and y.shape[1] > 1:
                y = torch.argmax(y, dim=1)
            model.zero_grad(set_to_none=True)
            out = model(x)
            loss = loss_fn(out, y.long())
            loss.backward()
            for m, w in params:
                if w.grad is None:
                    continue
                contrib = (w.detach() * w.grad.detach()).reshape(w.size(0), -1).sum(dim=1)
                grads[id(m)] = grads.get(id(m), 0) + contrib
            seen += 1
            if seen >= max(1, int(n_batches)):
                break
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)
    for m, _ in params:
        if id(m) in grads:
            _TAYLOR_SCORES[id(m)] = grads[id(m)].abs()
    return len(_TAYLOR_SCORES)


def _taylor_per_filter(layer: nn.Module, weight: torch.Tensor) -> torch.Tensor:
    """Bound Taylor score; L1 fallback when no score is bound for this layer. Dead filters 0."""
    score = _TAYLOR_SCORES.get(id(layer))
    cout = int(weight.size(0))
    dead = weight.reshape(cout, -1).abs().sum(dim=1) <= 0
    if score is None or int(score.numel()) != cout:
        scores = weight.reshape(cout, -1).abs().sum(dim=1)
    else:
        scores = score.to(device=weight.device, dtype=weight.dtype)
    scores = scores.clone()
    scores[dead] = 0
    return scores


# ------------------------------------------------------------------ data criteria by module name (SPECTRA_CUT_IMPORTANCE)

_MEASURED_SCORES: Dict[int, torch.Tensor] = {}
_MEASURED_STATE: Dict[str, bool] = {"bound": False}
_REDUND_SCORES: Dict[int, torch.Tensor] = {}
_REDUND_STATE: Dict[str, bool] = {"bound": False}
_GROUPED_TABLES = {"measured": (_MEASURED_SCORES, _MEASURED_STATE), "redundancy": (_REDUND_SCORES, _REDUND_STATE)}
_NAMED_SCORES: Dict[str, object] = {"mode": None, "scores": None}


def _positive_scores(raw: torch.Tensor, tie: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    ``raw`` (higher = more important, any sign) as a strictly positive float64 CPU vector in the same order, its
    largest entry 1.

    ``select_group_survivors`` and ``select_surviving_filters`` read a score of 0 as a filter that is already removed
    and keep ``rate`` of the *others*, so a data score must stay above 0 on every filter that is alive: a Taylor score
    is exactly 0 for a filter the loss does not reach (a ReLU that never fires), and a measured loss rise is 0 or
    negative for a channel whose removal does no harm. Entries above 0 keep their values. The others are spread over a
    band below every one of them (1e-9 to 2e-9 of the largest entry) in the order of ``raw``, then of ``tie`` (the
    same channels' L1 scores, so that channels the data cannot tell apart fall back on magnitude), then of the index
    (the earlier channel survives first). A value that is not finite counts as the most important.
    """
    raw = raw.detach().double().cpu().reshape(-1).clone()
    n = int(raw.numel())
    if n == 0:
        return raw
    finite = torch.isfinite(raw)
    if not bool(finite.all()):  # above every finite entry; with none finite, all tie and the order is ``tie``'s
        top = float(raw[finite].max()) if bool(finite.any()) else 0.0
        raw[~finite] = 2.0 * top if top > 0.0 else (1.0 if bool(finite.any()) else 0.0)
    top = float(raw.max())
    base = (top if top > 0.0 else 1.0) * 1e-9
    values = raw.tolist()
    ties = tie.detach().double().cpu().reshape(-1).tolist() if tie is not None else []
    if len(ties) != n:
        ties = [0.0] * n
    rest = sorted((i for i in range(n) if values[i] <= 0.0), key=lambda i: (values[i], ties[i], -i))
    out = [value + 2.0 * base for value in values]
    for rank, i in enumerate(rest):
        out[i] = base * (1.0 + rank / float(len(rest)))
    out = torch.tensor(out, dtype=torch.float64)
    return out / out.max()


def taylor_scores_by_name(model: nn.Module, batches, device=None) -> Dict[str, torch.Tensor]:
    """
    ``{module name: score per output filter}`` of the first-order Taylor criterion for every Conv2d / Linear of
    ``model``: ``bind_taylor_scores`` over every batch of ``batches`` (a list of ``(x, y)``), read back by module name
    and made strictly positive (``_positive_scores``, ties to the filter's L1 norm). A layer the loss does not reach
    in eval mode has a first-order score of 0 on every filter, which leaves its filters in L1 order.

    Names survive ``copy.deepcopy`` and a structural resize of other layers, ids do not, so these scores can be bound
    to any copy of ``model`` (``bind_scores_by_name``). The model is left as it was found: every module's train / eval
    flag, every parameter's ``requires_grad`` and no gradient held. The id-keyed table ``bind_taylor_scores`` fills is
    emptied again. Gradients are enabled here whatever the caller's context.
    """
    model = ddp.unwrap(model)
    batches = list(batches)
    out: Dict[str, torch.Tensor] = {}
    if not batches:
        return out
    flags = [(param, param.requires_grad) for param in model.parameters()]
    modes = [(module, module.training) for module in model.modules()]
    try:
        with torch.enable_grad():
            bind_taylor_scores(model, batches, device, n_batches=len(batches))
        for name, module in model.named_modules():
            if not isinstance(module, PRUNABLE_TYPES) or getattr(module, "weight", None) is None:
                continue
            weight = module.weight.detach()
            l1 = weight.reshape(weight.size(0), -1).abs().sum(dim=1)
            score = _TAYLOR_SCORES.get(id(module))
            out[name] = _positive_scores(torch.zeros_like(l1) if score is None else score, l1)
    finally:
        _TAYLOR_SCORES.clear()
        for param, flag in flags:
            param.requires_grad_(flag)
        for module, training in modes:
            module.training = training
    return out


def _consumer_masks(group, device):
    """
    ``(masks, reason)``: where a channel of ``group`` can be zeroed on its way into every layer that reads it.
    ``masks`` holds one ``(module, dim, size, {channel: input indices})`` per consumer: ``dim`` is the input axis the
    indices address (1 for a Conv2d, the last for a Linear), ``size`` that axis' length, and a channel's indices are
    its positions in the consumer's input as ``channel_groups.Ref`` gives them (``positions`` / ``producer_idx``, so a
    concatenation's offset and a channel shuffle are followed; a Linear behind a flatten reads each channel as a run
    of ``in_features / total`` inputs, as ``_expand_indices_for_flatten`` slices it). ``reason`` is None, or says why
    a consumer cannot be masked (``masks`` is then None): the same cases in which ``prune_group_structurally`` cannot
    resize it.
    """
    width = int(group.width)
    merged: Dict[int, tuple] = {}
    for ref in group.consumers:
        module, total = ref.module, int(ref.total)
        if isinstance(module, nn.Conv2d):
            dim, size, span = 1, int(module.in_channels), 1
            if size != total:
                return None, "a Conv2d consumer's input is not as wide as the traced tensor"
        elif isinstance(module, nn.Linear):
            dim, size = -1, int(module.in_features)
            if total <= 0 or size % total != 0:
                return None, "a Linear consumer does not read a whole number of inputs per channel"
            span = size // total
        else:
            return None, f"a consumer is a {type(module).__name__}, neither Conv2d nor Linear"
        positions = [int(p) for p in ref.positions]
        channels = [int(c) for c in ref.producer_idx] if ref.producer_idx else list(range(len(positions)))
        if len(channels) != len(positions) or (not ref.producer_idx and len(positions) != width):
            return None, "a consumer reads a part of the group that is not indexed by channel"
        entry = merged.setdefault(id(module), (module, dim, size, {}))
        for channel, position in zip(channels, positions):
            if not (0 <= channel < width and 0 <= position < total):
                return None, "a consumer's channel map is out of range"
            entry[3].setdefault(channel, []).extend(range(position * span, (position + 1) * span))
    masks = [(module, dim, size, {channel: torch.tensor(sorted(set(index)), dtype=torch.long, device=device)
                                  for channel, index in cols.items()})
             for module, dim, size, cols in merged.values()]
    return masks, None


def _mask_hook(dim: int, size: int, cols: dict, state: dict):
    """A forward pre-hook that hands its module a copy of the input with the indices of ``state["channel"]`` zeroed
    along ``dim`` (the input itself is not touched: another layer may read it). ``state["fired"]`` collects the
    modules reached with an input of the expected ``size``; anything else is noted in ``state["bad"]``."""
    def hook(module, args):
        channel = state["channel"]
        if channel is None:
            return None
        x = args[0] if args else None
        if not torch.is_tensor(x) or x.dim() < 2 or int(x.shape[dim]) != size:
            state["bad"] = type(module).__name__
            return None
        state["fired"].add(id(module))
        index = cols.get(channel)
        if index is None:  # this consumer reads a part of the group that does not hold the channel
            return None
        return (x.index_fill(dim if dim >= 0 else x.dim() + dim, index, 0.0),) + tuple(args[1:])
    return hook


def _planned_groups(model: nn.Module, layers, names: Dict[int, str], info: dict) -> list:
    """The coupled groups a grouped data criterion scores: every prunable group at least two channels wide that has a
    producer or a depthwise layer (``layers`` None), else the groups of ``layers``, each once. What cannot be scored is
    added to ``info["unmeasured"]`` as ``(label, reason)``."""
    groups = channel_groups.build_channel_groups(model)
    targets, seen = [], set()
    if groups is None:
        info["unmeasured"].append(("the model", "it is not symbolically traceable"))
    elif layers is None:
        targets = [group for group in groups
                   if group.prunable and int(group.width) >= 2 and (group.producers or group.depthwise)]
    else:
        for layer in layers:
            label = names.get(id(layer), type(layer).__name__)
            group = channel_groups.group_of(groups, layer)
            if group is None:
                info["unmeasured"].append((label, "the layer produces no channel group"))
            elif not group.prunable:
                info["unmeasured"].append((label, f"its group is not prunable ({group.reason})"))
            elif int(group.width) >= 2 and id(group) not in seen:
                seen.add(id(group))
                targets.append(group)
    return targets


@torch.no_grad()
def measured_scores_by_name(model: nn.Module, batches, layers=None,
                            report: Optional[dict] = None) -> Dict[str, torch.Tensor]:
    """
    ``{module name: score per channel}`` of the ``measured`` criterion: for each coupled group, the score of channel c
    is the rise of the mean cross-entropy over ``batches`` (a list of ``(x, y)`` train batches) when c alone is
    removed from the group, with the model in eval mode, its BatchNorm statistics untouched and no gradient.

    A channel is removed the way the structural cut removes it: it is zeroed in the input of *every* layer that
    reads the group (``_consumer_masks``, forward pre-hooks; no weight is written). That is what cutting it from every
    producer of the group at once computes, whatever lies between a producer and a reader (the producer's own
    BatchNorm, a depthwise convolution and its BatchNorm, a residual sum fed by several producers, a BatchNorm that
    reads the residual stream before the next convolution), and it needs nothing ``channel_groups`` does not expose.
    One forward per channel and batch; a channel that is all zeros in every producer is not measured.

    ``layers`` (None: every prunable group at least two channels wide) names layers of ``model`` whose groups are
    measured. Every producer and depthwise layer of a measured group gets the group's vector under its own name, made
    strictly positive (``_positive_scores``, ties to the group's L1 score). A layer whose group cannot be measured
    gets no entry, so a cut of it ranks by L1 (``_measured_per_filter``); ``report`` (a dict, filled when given) lists
    those under ``unmeasured`` as ``(names, reason)``, beside ``groups``, ``channels`` (forwards per batch),
    ``batches``, ``base_loss``, ``seconds`` and ``raw`` (``{sorted producer names: loss rise per channel}``).
    Every module's train / eval flag is put back.
    """
    started = time.perf_counter()
    model = ddp.unwrap(model)
    device = next(model.parameters()).device
    prepared = []
    for x, y in batches:
        if y.dim() > 1 and y.shape[1] > 1:
            y = torch.argmax(y, dim=1)
        prepared.append((x.to(device), y.long().to(device)))
    count = sum(int(y.numel()) for _x, y in prepared)
    if count == 0:
        raise ValueError("the measured criterion needs at least one calibration batch")
    info = {"groups": 0, "channels": 0, "batches": len(prepared), "unmeasured": [], "raw": {}, "base_loss": None,
            "seconds": 0.0}
    out: Dict[str, torch.Tensor] = {}
    loss_fn = nn.CrossEntropyLoss(reduction="sum")

    def loss_sum():
        value = None
        for x, y in prepared:
            term = loss_fn(model(x), y).double()
            value = term if value is None else value + term
        return value

    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        names = {id(module): name for name, module in model.named_modules()}
        targets = _planned_groups(model, layers, names, info)
        base = float(loss_sum()) / count if targets else None
        info["base_loss"] = base
        for group in targets:
            members = list(group.producers) + list(group.depthwise)
            width = int(group.width)
            key = tuple(sorted(names.get(id(member), "?") for member in members))
            if any(id(member) not in names or layer_width(member) != width for member in members):
                info["unmeasured"].append(("+".join(key), "a layer owns only part of the group"))
                continue
            masks, reason = _consumer_masks(group, device)
            live, sums = [], []
            if reason is None:
                dead = None
                for member in members:
                    gone = member.weight.detach().reshape(width, -1).abs().sum(dim=1) <= 0
                    dead = gone if dead is None else dead & gone
                live = [channel for channel, gone in enumerate(dead.tolist()) if not gone]
                state = {"channel": None, "fired": set(), "bad": None}
                handles = [module.register_forward_pre_hook(_mask_hook(dim, size, cols, state))
                           for module, dim, size, cols in masks]
                try:
                    for channel in (live if masks else ()):  # no reader: no channel changes the loss
                        state["channel"] = channel
                        sums.append(loss_sum())
                        if len(sums) == 1 and (state["bad"] is not None or len(state["fired"]) != len(masks)):
                            reason = "a consumer was not reached with the traced input"
                            break
                finally:
                    state["channel"] = None
                    for handle in handles:
                        handle.remove()
            if reason is not None:
                info["unmeasured"].append(("+".join(key), reason))
                continue
            raw = torch.zeros(width, dtype=torch.float64)
            if sums:
                raw[torch.tensor(live, dtype=torch.long)] = torch.stack(sums).cpu() / count - base
            vector = _positive_scores(raw, group_importance(group, "l1"))
            for member in members:
                out[names[id(member)]] = vector
            info["raw"][key] = raw
            info["groups"] += 1
            info["channels"] += len(sums)
    finally:
        for module, training in modes:
            module.training = training
    info["seconds"] = time.perf_counter() - started
    if report is not None:
        report.update(info)
    return out


# ------------------------------------------------------------------ redundancy: how well the others predict a channel

REDUNDANCY_ROWS = 4096      # rows (samples x positions) kept per calibration batch, by a fixed stride
REDUNDANCY_RIDGE = 1e-3     # of the mean variance, added to the Gram matrix's diagonal
REDUNDANCY_REFRESH = 64     # removals between two fresh inverses (the downdate drifts)


def _redundancy_reader(group):
    """``(module, positions)`` of the first consumer of ``group`` that is a Conv2d whose ``Ref`` covers the whole group:
    its ``producer_idx`` (empty, read as ``0..len(positions)-1``) holds every channel ``0..width-1`` once, at ``width``
    distinct positions of an input as wide as the traced tensor. ``positions[c]`` is channel c's input index. None when
    no consumer qualifies. (``channel_groups`` gives a full-width reader ``producer_idx = 0..width-1``, not an empty
    tuple.)"""
    width = int(group.width)
    for ref in group.consumers:
        module = ref.module
        if not isinstance(module, nn.Conv2d):
            continue
        positions = [int(p) for p in ref.positions]
        channels = [int(c) for c in ref.producer_idx] if ref.producer_idx else list(range(len(positions)))
        size = int(module.in_channels)
        if (len(positions) != width or len(channels) != width or sorted(channels) != list(range(width))
                or int(ref.total) != size or len(set(positions)) != width
                or min(positions) < 0 or max(positions) >= size):
            continue
        by_channel = [0] * width
        for channel, position in zip(channels, positions):
            by_channel[channel] = position
        return module, by_channel
    return None


@torch.no_grad()
def _reader_rows(model: nn.Module, module: nn.Conv2d, positions, inputs):
    """
    ``(rows, reason)``: the group's channels at the input of ``module`` over ``inputs`` (a list of input tensors, one
    forward each, in the model's current mode). A forward pre-hook takes the input ``x`` (N, C_in, H, W), reads the rows
    samples x positions (N * H * W of them, kept at most ``REDUNDANCY_ROWS`` by a fixed stride: rows 0, s, 2s, ...) and
    the columns ``positions``, and copies them out (float64, CPU), so a later in-place layer cannot change them. The
    batches are stacked: (rows, width). ``reason`` is None, or says why the reader could not be read (``rows`` is then
    None).
    """
    parts, bad = [], []
    index = torch.tensor(positions, dtype=torch.long)

    def hook(_module, args):
        x = args[0] if args else None
        if not torch.is_tensor(x) or x.dim() != 4 or int(x.shape[1]) != int(module.in_channels):
            bad.append(type(_module).__name__)
            return None
        n, c, h, w = (int(s) for s in x.shape)
        total = n * h * w
        stride = max(1, -(-total // REDUNDANCY_ROWS))
        rows = torch.arange(0, total, stride, device=x.device)
        taken = x.detach().reshape(n, c, h * w)[rows // (h * w), :, rows % (h * w)]      # (rows, C_in)
        parts.append(taken.index_select(1, index.to(x.device)).double().cpu())
        return None

    handle = module.register_forward_pre_hook(hook)
    try:
        for x in inputs:
            model(x)
    finally:
        handle.remove()
    if bad or len(parts) < len(inputs):
        return None, "the reader was not reached with the traced input"
    return torch.cat(parts, dim=0), None


def _redundancy_gram(rows: torch.Tensor) -> torch.Tensor:
    """``G = A^T A / n`` of the centred columns of ``rows`` (float64), plus ``REDUNDANCY_RIDGE`` times the mean of its
    diagonal on the diagonal (1e-12 when that mean is not above 0)."""
    centred = rows - rows.mean(dim=0, keepdim=True)
    gram = centred.t() @ centred / float(rows.shape[0])
    mean = float(torch.diagonal(gram).mean())
    ridge = REDUNDANCY_RIDGE * mean if mean > 0.0 else 1e-12
    return gram + ridge * torch.eye(int(gram.shape[0]), dtype=gram.dtype)


def _redundancy_order(gram: torch.Tensor, alive, tie=None, refresh: int = REDUNDANCY_REFRESH, trace=None):
    """
    The channels of ``alive`` (indices into ``gram``) in the order greedy backward elimination removes them, the last
    one that remains at the end. ``P`` is the inverse of ``gram`` restricted to the channels that remain; at each step
    the channel with the smallest conditional variance ``1 / P[j, j]`` goes (ties: the smaller ``tie`` value, then
    the larger index), and ``P`` is downdated, ``P - outer(P[:, j], P[j, :]) / P[j, j]`` with row and column j
    dropped. ``P`` is recomputed by a fresh inverse every ``refresh`` removals (and when a diagonal entry of the
    downdated ``P`` is not above 0). ``trace`` (a list, if given) gets ``(remaining indices, P)`` after each removal.
    """
    remaining = [int(i) for i in alive]
    order = []
    if not remaining:
        return order
    ties = [float(v) for v in tie] if tie is not None else [0.0] * int(gram.shape[0])
    inverse, since = None, 0
    while len(remaining) > 1:
        if inverse is not None and since > 0 and bool((torch.diagonal(inverse) <= 0).any()):
            inverse = None
        if inverse is None or since >= refresh:
            index = torch.tensor(remaining, dtype=torch.long)
            inverse = torch.linalg.inv(gram[index][:, index])
            since = 0
        cond = 1.0 / torch.diagonal(inverse)
        near = torch.nonzero(cond == cond.min()).flatten().tolist()
        if not near:
            raise ValueError("the conditional variances are not finite")
        k = min(near, key=lambda p: (ties[remaining[p]], -remaining[p]))
        order.append(remaining[k])
        keep = torch.tensor([p for p in range(len(remaining)) if p != k], dtype=torch.long)
        column, row = inverse[:, k].clone(), inverse[k, :].clone()
        inverse = (inverse - torch.outer(column, row) / inverse[k, k])[keep][:, keep]
        del remaining[k]
        since += 1
        if trace is not None:
            trace.append((list(remaining), inverse.clone()))
    order.append(remaining[0])
    return order


@torch.no_grad()
def redundancy_scores_by_name(model: nn.Module, batches, layers=None,
                              report: Optional[dict] = None) -> Dict[str, torch.Tensor]:
    """
    ``{module name: score per channel}`` of the ``redundancy`` criterion: for each coupled group, the order in which
    greedy backward elimination removes its channels (``_redundancy_order``) on the Gram matrix of the group's channels
    at the input of its first reader, over the calibration TRAIN ``batches`` (a list of ``(x, y)``; only ``x`` is
    used), the model in eval mode, no gradient and nothing written.

    The reader is the first consumer that is a Conv2d whose ``Ref`` covers the whole group (``_redundancy_reader``);
    a group without one is not scored. The first channel removed scores 1 and the last one that remains scores the number of
    channels that are alive (not all zeros in every producer and depthwise layer, as ``measured`` decides); a dead
    channel scores 0. The vector goes through ``_positive_scores`` (ties to the group's L1 score), so every alive
    channel stays above 0 and a cut under this criterion lands on L1's widths. Every producer and depthwise layer of a
    scored group gets the group's vector under its own name. A group that cannot be scored gets no entry, so a cut of it
    ranks by L1; ``report`` (a dict, filled when given) lists those under ``unmeasured`` as ``(names, reason)``, beside
    ``groups``, ``channels`` (alive channels scored), ``batches``, ``seconds`` and ``raw`` (``{sorted producer names:
    removal position per channel}``). Every module's train / eval flag is put back.
    """
    started = time.perf_counter()
    model = ddp.unwrap(model)
    device = next(model.parameters()).device
    inputs = [x.to(device) for x, _y in batches]
    if not inputs:
        raise ValueError("the redundancy criterion needs at least one calibration batch")
    info = {"groups": 0, "channels": 0, "batches": len(inputs), "unmeasured": [], "raw": {}, "base_loss": None,
            "seconds": 0.0}
    out: Dict[str, torch.Tensor] = {}
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        names = {id(module): name for name, module in model.named_modules()}
        for group in _planned_groups(model, layers, names, info):
            members = list(group.producers) + list(group.depthwise)
            width = int(group.width)
            key = tuple(sorted(names.get(id(member), "?") for member in members))
            if any(id(member) not in names or layer_width(member) != width for member in members):
                info["unmeasured"].append(("+".join(key), "a layer owns only part of the group"))
                continue
            reader = _redundancy_reader(group)
            if reader is None:
                info["unmeasured"].append(("+".join(key), "no full-width Conv2d reader"))
                continue
            rows, reason = _reader_rows(model, reader[0], reader[1], inputs)
            gram = _redundancy_gram(rows) if rows is not None else None
            if gram is not None and not bool(torch.isfinite(gram).all()):
                reason = "the reader's input is not finite"
            if reason is None:
                dead = None
                for member in members:
                    gone = member.weight.detach().reshape(width, -1).abs().sum(dim=1).cpu() <= 0
                    dead = gone if dead is None else dead & gone
                alive = [channel for channel, gone in enumerate(dead.tolist()) if not gone]
                l1 = group_importance(group, "l1")
                tie = l1.detach().double().cpu().tolist() if l1 is not None and int(l1.numel()) == width else None
                try:
                    order = _redundancy_order(gram, alive, tie)
                except (RuntimeError, ValueError):
                    order, reason = [], "its Gram matrix could not be inverted"
            if reason is not None:
                info["unmeasured"].append(("+".join(key), reason))
                continue
            raw = torch.zeros(width, dtype=torch.float64)
            for position, channel in enumerate(order, start=1):
                raw[channel] = float(position)
            vector = _positive_scores(raw, torch.tensor(tie, dtype=torch.float64) if tie is not None else None)
            for member in members:
                out[names[id(member)]] = vector
            info["raw"][key] = raw
            info["groups"] += 1
            info["channels"] += len(alive)
    finally:
        for module, training in modes:
            module.training = training
    info["seconds"] = time.perf_counter() - started
    if report is not None:
        report.update(info)
    return out


def data_scores(model: nn.Module, mode: str, batches, layers=None, log=None, source: str = "") -> Dict[str, torch.Tensor]:
    """
    The name-keyed scores of a data criterion (``DATA_MODES``) for ``model`` on ``batches`` (a list of ``(x, y)``
    calibration TRAIN batches, all of them used): ``taylor_scores_by_name`` (every layer, in one pass per batch) or
    ``measured_scores_by_name`` or ``redundancy_scores_by_name`` (the groups of ``layers``; None for all). With ``log`` one line says what was scored
    and how long it took, ``source`` naming whose cut it is for:
    ``[eval] cut scores <mode>: <channels> channels of <groups> groups on <n> train batches in <s> s (<source>)``,
    with a WARNING naming every group that could not be measured and ranks by L1 instead.
    """
    started = time.perf_counter()
    batches = list(batches)
    where = f" ({source})" if source else ""
    if mode == "taylor":
        scores = taylor_scores_by_name(model, batches)
        if log is not None:
            log(f"[eval] cut scores taylor: {len(scores)} layers on {len(batches)} train batches in "
                f"{time.perf_counter() - started:.1f} s{where}")
        return scores
    if mode not in GROUPED_MODES:
        raise ValueError(f"data_scores: {mode!r} is not a data criterion; expected one of {DATA_MODES}")
    report: dict = {}
    scorer = measured_scores_by_name if mode == "measured" else redundancy_scores_by_name
    scores = scorer(model, batches, layers=layers, report=report)
    if log is not None:
        line = (f"[eval] cut scores {mode}: {report['channels']} channels of {report['groups']} groups on "
                f"{report['batches']} train batches in {report['seconds']:.1f} s{where}")
        if report["unmeasured"]:
            shown = "; ".join(f"{label}: {reason}" for label, reason in report["unmeasured"][:4])
            line += (f"; WARNING {len(report['unmeasured'])} not measured, ranked by L1 ({shown}"
                     + ("; ..." if len(report["unmeasured"]) > 4 else "") + ")")
        log(line)
    return scores


def _score_table(mode: str) -> Dict[int, torch.Tensor]:
    if mode == "taylor":
        return _TAYLOR_SCORES
    if mode == "measured":
        return _MEASURED_SCORES
    if mode == "redundancy":
        return _REDUND_SCORES
    raise ValueError(f"{mode!r} is not a data criterion; expected one of {DATA_MODES}")


def bind_scores_by_name(model: nn.Module, mode: str, scores: Dict[str, torch.Tensor]) -> int:
    """
    Bind name-keyed data scores (``data_scores``) to the modules ``model`` holds *now*, for ``filter_importance`` /
    ``group_importance`` under ``mode``: the id-keyed table of ``mode`` is emptied and refilled with every Conv2d /
    Linear of ``model`` whose name has a score of its width. Call it right before each cut of a copy that is being
    resized (a structural cut replaces the layers that read the group, so their ids change and their names do not).
    The scores stay in force by name until ``unbind_scores``, so ``rebind_named_scores`` can re-key them for the
    backup copy ``prune_current_model`` restores. Returns the number of layers bound.
    """
    table = _score_table(mode)
    table.clear()
    bound = 0
    for name, module in ddp.unwrap(model).named_modules():
        score = scores.get(name)
        if score is None or not isinstance(module, PRUNABLE_TYPES) or int(score.numel()) != layer_width(module):
            continue
        table[id(module)] = score
        bound += 1
    if mode in _GROUPED_TABLES:
        _GROUPED_TABLES[mode][1]["bound"] = True
    _NAMED_SCORES.update(mode=mode, scores=scores)
    return bound


def rebind_named_scores(model: nn.Module) -> int:
    """Re-key the name-keyed scores now in force (``bind_scores_by_name``) for ``model``, another copy of the same
    network: ``prune_current_model`` calls it after it restores its backup. Nothing happens, and 0 is returned, when
    no scores are in force by name (every run without a data criterion of ``SPECTRA_CUT_IMPORTANCE``)."""
    if _NAMED_SCORES["scores"] is None:
        return 0
    return bind_scores_by_name(model, _NAMED_SCORES["mode"], _NAMED_SCORES["scores"])


def unbind_scores() -> None:
    """Drop the name-keyed scores in force and empty their id-keyed table, so no later ranking reads them."""
    mode = _NAMED_SCORES["mode"]
    if mode is not None:
        _score_table(mode).clear()
    if mode in _GROUPED_TABLES:
        _GROUPED_TABLES[mode][1]["bound"] = False
    _NAMED_SCORES.update(mode=None, scores=None)


def scores_bound(mode: str) -> bool:
    """True while name-keyed scores of ``mode`` are in force (between ``bind_scores_by_name`` and ``unbind_scores``)."""
    return _NAMED_SCORES["mode"] == mode and _NAMED_SCORES["scores"] is not None


def has_bound_score(layer: nn.Module, mode: str) -> bool:
    """True when ``layer`` has a bound score of its own width under the data criterion ``mode``."""
    score = _score_table(mode).get(id(layer))
    return score is not None and int(score.numel()) == layer_width(layer)


_GROUPED_WHAT = {"measured": "a loss rise measured on calibration batches",
                 "redundancy": "how well the other channels of its group predict it, read on calibration batches"}


def _grouped_per_filter(layer: nn.Module, weight: torch.Tensor, mode: str) -> torch.Tensor:
    """Bound score of the grouped data criterion ``mode`` (``GROUPED_MODES``); dead filters 0. With no scores of that
    mode bound at all it raises: this criterion has no meaning without them, and a silent L1 ranking would pass for it.
    While scores are bound, a layer without one (its group could not be scored, which ``data_scores`` logs) ranks by L1."""
    scores_table, state = _GROUPED_TABLES[mode]
    if not state["bound"]:
        raise ValueError(f"filter ranking {mode!r} has no scores bound: it ranks by {_GROUPED_WHAT[mode]}, "
                         f"which SPECTRA_CUT_IMPORTANCE={mode} binds before each cut "
                         f"(pruning.bind_scores_by_name); it is refused rather than ranked by L1")
    score = scores_table.get(id(layer))
    cout = int(weight.size(0))
    dead = weight.reshape(cout, -1).abs().sum(dim=1) <= 0
    if score is None or int(score.numel()) != cout:
        scores = weight.reshape(cout, -1).abs().sum(dim=1)
    else:
        scores = score.to(device=weight.device, dtype=weight.dtype)
    scores = scores.clone()
    scores[dead] = 0
    return scores


def _measured_per_filter(layer: nn.Module, weight: torch.Tensor) -> torch.Tensor:
    """Bound ``measured`` score; dead filters 0 (``_grouped_per_filter``)."""
    return _grouped_per_filter(layer, weight, "measured")


def _measured_group_scores(group) -> Optional[torch.Tensor]:
    """The bound ``measured`` score of each channel of ``group`` (``_grouped_group_scores``)."""
    return _grouped_group_scores(group, "measured")


def _grouped_group_scores(group, mode: str) -> Optional[torch.Tensor]:
    """The bound score of each channel of ``group`` under the grouped data criterion ``mode``: one vector for the whole
    group (``measured``: the loss rise with the channel removed from every producer at once; ``redundancy``: the removal
    order of its Gram matrix), not a vote per producer. A channel scores 0 only
    when it is all zeros in every producer and depthwise layer, the channels an L1 vote also scores 0. None when the
    group's layers do not all hold that one vector (``group_importance`` then falls back to the vote)."""
    scores_table = _GROUPED_TABLES[mode][0]
    members = list(group.producers) + list(group.depthwise)
    width = int(group.width)
    if not members:
        return None
    score = scores_table.get(id(members[0]))
    if score is None or int(score.numel()) != width:
        return None
    dead = None
    for member in members:
        weight = member.weight.detach()
        if scores_table.get(id(member)) is not score or int(weight.size(0)) != width:
            return None
        gone = weight.reshape(width, -1).abs().sum(dim=1) <= 0
        dead = gone if dead is None else dead & gone
    weight = members[0].weight.detach()
    out = score.to(device=weight.device, dtype=weight.dtype).clone()
    out[dead] = 0
    return out


_RANDOM_RANK: Dict[str, object] = {"gen": None, "seed": None}


def _random_rank_env_seed() -> int:
    for key in ("SPECTRA_CUT_RANK_SEED", "SPECTRA_SEED"):
        raw = os.environ.get(key, "").strip()
        if raw:
            try:
                return int(raw)
            except ValueError as error:
                raise ValueError(f"{key}={raw!r}: expected an integer") from error
    return 0


def reset_random_rank(seed: Optional[int] = None) -> int:
    """(Re)seed the ``random`` ranking's CPU generator: ``seed``, else ``SPECTRA_CUT_RANK_SEED``, else
    ``SPECTRA_SEED``, else 0. The generator is process-wide, created on first use, and advanced on every call
    of ``filter_importance(..., "random")``; it never touches the global torch RNG. Returns the seed."""
    seed = _random_rank_env_seed() if seed is None else int(seed)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    _RANDOM_RANK.update(gen=gen, seed=seed)
    return seed


def random_rank_seed() -> int:
    """The seed of the ``random`` ranking's generator now in force (the one it would take, before first use)."""
    return int(_RANDOM_RANK["seed"]) if _RANDOM_RANK["gen"] is not None else _random_rank_env_seed()


def _random_per_filter(weight: torch.Tensor) -> torch.Tensor:
    """u_i in (0, 1] per output filter (``1 - rand``), 0 for an all-zero filter; float32 on the weight's device."""
    if _RANDOM_RANK["gen"] is None:
        reset_random_rank()
    cout = int(weight.size(0))
    u = 1.0 - torch.rand(cout, generator=_RANDOM_RANK["gen"], dtype=torch.float32)
    alive = weight.reshape(cout, -1).abs().sum(dim=1) > 0
    return u.to(device=weight.device) * alive.to(dtype=torch.float32)


def filter_importance_mode(mode: Optional[str] = None) -> str:
    """
    Ranking in force: an explicit ``mode`` (the agent's *action* may carry one when the
    action menu is ``(rate, ranking)`` pairs — ``--action_rankings``), else the environment
    default ``SPECTRA_FILTER_IMPORTANCE``.
    """
    if mode:
        return normalize_importance_mode(mode)
    return normalize_importance_mode(os.environ.get("SPECTRA_FILTER_IMPORTANCE", "l1"))


_BN_ABS_GAMMA: Dict[int, torch.Tensor] = {}


def bind_bn_scales(model: Optional[nn.Module]) -> None:
    """
    Pair each Conv/Linear with the next BatchNorm in module order (Network Slimming).

    Required before ``bn_scale`` ranking. Safe to call on every prune: the map is rebuilt
    from current weights, including after a structural resize.
    """
    _BN_ABS_GAMMA.clear()
    if model is None:
        return
    mods = list(model.modules())
    for i, module in enumerate(mods):
        if not isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)):
            continue
        out_n = int(module.out_channels) if hasattr(module, "out_channels") else int(module.out_features)
        for nxt in mods[i + 1 : i + 8]:
            if isinstance(nxt, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                gamma = nxt.weight.detach().abs()
                if int(gamma.numel()) == out_n:
                    _BN_ABS_GAMMA[id(module)] = gamma
                break
            if isinstance(nxt, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)):
                break


def filter_importance(layer: nn.Module, mode: Optional[str] = None) -> torch.Tensor:
    """
    Per-output-filter score; higher = more likely to survive.

    Default is L1 magnitude (Li et al. 2017). ``l2`` / ``svd`` / ``fpgm`` are drop-in
    weight-only criteria at group level (SPA 2024). ``bn_scale`` uses the following BN's
    ``|γ|`` when ``bind_bn_scales`` has paired it. All of these are zero iff the filter is
    all zeros, so ``alive_filters`` stays well-defined. ``mode`` overrides the environment
    default for one call (ranking chosen by the action). ``random`` draws a fresh score per call
    (see the module docstring). ``measured`` and ``redundancy`` read the scores ``bind_scores_by_name`` bound and
    raise when none are bound.
    """
    weight = layer.weight.detach()
    mode = filter_importance_mode(mode)
    if mode == "l2":
        return weight.reshape(weight.size(0), -1).pow(2).sum(dim=1).sqrt()
    if mode == "svd":
        return _nuclear_per_filter(weight)
    if mode == "fpgm":
        return _fpgm_per_filter(weight)
    if mode == "bn_scale":
        return _bn_scale_per_filter(layer, weight)
    if mode == "taylor":
        return _taylor_per_filter(layer, weight)
    if mode in GROUPED_MODES:
        return _grouped_per_filter(layer, weight, mode)
    if mode == "random":
        return _random_per_filter(weight)
    return weight.reshape(weight.size(0), -1).abs().sum(dim=1)


def _fpgm_per_filter(weight: torch.Tensor) -> torch.Tensor:
    """Sum of L2 distances to other filters (He et al. CVPR 2019 FPGM). Dead filters score 0."""
    cout = int(weight.size(0))
    flat = weight.reshape(cout, -1)
    alive = flat.abs().sum(dim=1) > 0
    dist = torch.cdist(flat.to(dtype=torch.float32), flat.to(dtype=torch.float32), p=2)
    scores = dist.sum(dim=1).to(dtype=weight.dtype)
    return scores * alive.to(dtype=weight.dtype)


def _bn_scale_per_filter(layer: nn.Module, weight: torch.Tensor) -> torch.Tensor:
    """|γ| of the paired BN; L1 fallback when no BN is bound or widths differ."""
    gamma = _BN_ABS_GAMMA.get(id(layer))
    cout = int(weight.size(0))
    dead = weight.reshape(cout, -1).abs().sum(dim=1) <= 0
    if gamma is None or int(gamma.numel()) != cout:
        scores = weight.reshape(cout, -1).abs().sum(dim=1)
    else:
        scores = gamma.to(device=weight.device, dtype=weight.dtype)
    scores = scores.clone()
    scores[dead] = 0
    return scores


def _nuclear_per_filter(weight: torch.Tensor) -> torch.Tensor:
    """Sum of singular values of each output filter as a matrix (Cin × spatial)."""
    cout = int(weight.size(0))
    if weight.dim() <= 2:
        # Linear / 1-D: a row's only singular value is its Euclidean norm.
        return weight.reshape(cout, -1).norm(dim=1)
    cin = int(weight.size(1))
    unfolded = weight.reshape(cout, cin, -1)
    # svdvals is defined on the last two dims; fully zero filters yield 0.
    return torch.linalg.svdvals(unfolded).sum(dim=1)


def alive_filters(layer: nn.Module) -> torch.Tensor:
    """Indices of filters that are not entirely zero (i.e. not previously masked out)."""
    return torch.nonzero(filter_importance(layer) > 0, as_tuple=False).flatten()


def target_width(alive_count: int, compression_rate: float) -> int:
    """
    How many channels a compression rate should leave alive.

    This used to be ``ceil(rate * alive)``, which silently turned small rates on narrow
    layers into no-ops: ``ceil(0.9 * 6) == 6`` keeps every filter, so the environment applied
    nothing while the agent was still rewarded or punished for the action. An action that
    cannot change the environment is pure noise in the RL signal, and on the thin ResNets in
    the database (widths of 6-16 channels) it fired constantly.

    The target is now the nearest width, with the guarantee that asking for *any* compression
    removes at least one channel.
    """
    if alive_count <= 1 or compression_rate >= 1.0:
        return max(alive_count, 1)
    target = int(round(compression_rate * alive_count))
    return max(1, min(target, alive_count - 1))


def select_surviving_filters(layer: nn.Module, compression_rate: float,
                             mode: Optional[str] = None) -> torch.Tensor:
    """
    Choose which output filters to keep.

    The target width is a fraction of the filters that are still alive, so repeated
    compression of the same layer compounds as the caller expects.
    """
    importance = filter_importance(layer, mode)
    alive = torch.nonzero(importance > 0, as_tuple=False).flatten()
    if alive.numel() == 0:  # fully masked already; keep one filter to stay runnable
        return torch.zeros(1, dtype=torch.long, device=importance.device)

    target = target_width(alive.numel(), compression_rate)

    # Highest-importance survivors, restored to ascending order so channel order is stable
    best = torch.topk(importance[alive], k=target).indices
    return torch.sort(alive[best]).values


def mask_layer_filters(layer: nn.Module, keep_idx: torch.Tensor) -> None:
    """Zero every filter outside `keep_idx`, preserving the layer's shape."""
    with torch.no_grad():
        mask = torch.zeros(layer_width(layer), dtype=torch.bool, device=layer.weight.device)
        mask[keep_idx] = True
        layer.weight[~mask] = 0
        if layer.bias is not None:
            layer.bias[~mask] = 0


def count_effective_parameters(model: nn.Module) -> int:
    """
    Parameter count that treats structurally-zero filters as removed.

    Needed so that *masked* fallback can be compared against structural ``numel`` counts.
    Eval ``param_ratio`` uses ``calc_num_parameters`` (shapes) and does **not** treat
    masked zeros as removed; quoting this helper as the thesis compression number
    overstates real size cut.
    """
    total = 0
    for module in model.modules():
        if isinstance(module, PRUNABLE_TYPES):
            weight = module.weight.detach()
            per_filter = weight.reshape(weight.size(0), -1)
            alive = (per_filter.abs().sum(dim=1) > 0)
            total += int(alive.sum().item()) * per_filter.size(1)
            if module.bias is not None:
                total += int(alive.sum().item())
        else:
            total += sum(p.numel() for p in module.parameters(recurse=False))
    return total


def _clone_conv(layer: nn.Conv2d, out_idx: torch.Tensor, in_idx: Optional[torch.Tensor],
                depthwise: bool = False) -> nn.Conv2d:
    weight = layer.weight.detach()
    if in_idx is not None and not depthwise:
        weight = weight[:, in_idx]
    weight = weight[out_idx]

    # A depthwise convolution holds one filter per input channel, so slicing the output
    # rows already slices the input channels; `groups` must shrink with them
    groups = out_idx.numel() if depthwise else layer.groups

    new_layer = nn.Conv2d(
        in_channels=weight.size(1) * groups,
        out_channels=weight.size(0),
        kernel_size=layer.kernel_size,
        stride=layer.stride,
        padding=layer.padding,
        dilation=layer.dilation,
        groups=groups,
        bias=layer.bias is not None,
        padding_mode=layer.padding_mode,
    ).to(layer.weight.device)

    with torch.no_grad():
        new_layer.weight.copy_(weight)
        if layer.bias is not None:
            new_layer.bias.copy_(layer.bias.detach()[out_idx])
    return new_layer


def _clone_linear(layer: nn.Linear, out_idx: torch.Tensor, in_idx: Optional[torch.Tensor]) -> nn.Linear:
    weight = layer.weight.detach()
    if in_idx is not None:
        weight = weight[:, in_idx]
    weight = weight[out_idx]

    new_layer = nn.Linear(
        in_features=weight.size(1),
        out_features=weight.size(0),
        bias=layer.bias is not None,
    ).to(layer.weight.device)

    with torch.no_grad():
        new_layer.weight.copy_(weight)
        if layer.bias is not None:
            new_layer.bias.copy_(layer.bias.detach()[out_idx])
    return new_layer


def _clone_norm(layer: nn.Module, keep_idx: torch.Tensor) -> nn.Module:
    new_layer = type(layer)(
        num_features=keep_idx.numel(),
        eps=layer.eps,
        momentum=layer.momentum,
        affine=layer.affine,
        track_running_stats=layer.track_running_stats,
    ).to(next(layer.parameters(), torch.zeros(1)).device if layer.affine else keep_idx.device)

    with torch.no_grad():
        if layer.affine:
            new_layer.weight.copy_(layer.weight.detach()[keep_idx])
            new_layer.bias.copy_(layer.bias.detach()[keep_idx])
        if layer.track_running_stats:
            new_layer.running_mean.copy_(layer.running_mean.detach()[keep_idx])
            new_layer.running_var.copy_(layer.running_var.detach()[keep_idx])
            new_layer.num_batches_tracked.copy_(layer.num_batches_tracked.detach())
    return new_layer


def _expand_indices_for_flatten(keep_idx: torch.Tensor, old_width: int, in_features: int) -> Optional[torch.Tensor]:
    """
    Map surviving channels onto the input features of a Linear placed after a flatten.

    A flatten turns (C, H, W) into C*H*W, so channel ``c`` owns the contiguous block
    ``[c * H*W, (c + 1) * H*W)``.
    """
    if in_features % old_width != 0:
        return None
    spatial = in_features // old_width
    offsets = torch.arange(spatial, device=keep_idx.device)
    return (keep_idx.unsqueeze(1) * spatial + offsets.unsqueeze(0)).reshape(-1)


def surviving_input_channels(ref, group_width: int, keep_idx: torch.Tensor) -> torch.Tensor:
    """
    Input channels a consumer retains once one segment of its input has been pruned.

    A layer reading a concatenated tensor (a DenseNet block, an Inception branch merge) sees
    the pruned group as one slice of a wider input. ShuffleNet channel-shuffle scatters that
    slice across even/odd indices; a later ``chunk`` may expose only a subset of the group.
    ``ref.positions[j]`` is the consumer index for producer channel ``ref.producer_idx[j]``.
    """
    positions = list(ref.positions)
    producer_idx = list(getattr(ref, "producer_idx", None) or ())
    if not producer_idx or len(producer_idx) != len(positions):
        if len(positions) == group_width:
            producer_idx = list(range(group_width))
        else:
            # Legacy contiguous slice, clamped so arange cannot invert.
            device = keep_idx.device
            start = max(0, min(int(ref.offset), int(ref.total)))
            end = max(start, min(int(ref.offset) + int(group_width), int(ref.total)))
            before = torch.arange(0, start, device=device)
            span = end - start
            if span <= 0:
                kept = torch.arange(ref.total, device=device)
                return kept if kept.numel() else torch.zeros(1, dtype=torch.long, device=device)
            local = keep_idx[(keep_idx >= 0) & (keep_idx < span)]
            inside = start + local
            after = torch.arange(end, ref.total, device=device)
            parts = [p for p in (before, inside, after) if p.numel()]
            if not parts:
                return torch.zeros(1, dtype=torch.long, device=device)
            return torch.cat(parts)

    keep_local = {int(i) for i in keep_idx.detach().cpu().tolist()}
    drop = {int(pos) for pos, pidx in zip(positions, producer_idx) if int(pidx) not in keep_local}
    kept = [i for i in range(ref.total) if i not in drop]
    if not kept:
        kept = [0]
    return torch.tensor(kept, dtype=torch.long, device=keep_idx.device)


def group_importance(group, mode: Optional[str] = None) -> Optional[torch.Tensor]:
    """
    Importance of each channel position of a coupled group.

    DepGraph (Fang, Ma, Song, Mi, Wang, "DepGraph: Towards Any Structural Pruning",
    CVPR 2023, arXiv:2301.12900) requires coupled parameters to be *consistently*
    unimportant, not merely unimportant in one layer of the residual/concat group. SPA
    (Wang et al., arXiv:2403.18955) then wraps any per-filter criterion into that group.
    SPECTRA does both: every producer votes on the same channel index via
    ``filter_importance``, each vote is normalised by its own maximum (so a 3x3 conv cannot
    outvote a 1x1 shortcut just by having larger weights), and the votes are summed.

    ``measured`` and ``redundancy`` are the exception: their score is taken on the whole group at once (the loss rise
    when the channel leaves every producer together; the removal order of the group's Gram matrix), so the group's
    one bound vector is returned as it is (``_grouped_group_scores``).
    """
    grouped = filter_importance_mode(mode)
    if grouped in GROUPED_MODES:
        shared = _grouped_group_scores(group, grouped)
        if shared is not None:
            return shared
    votes = []
    for producer in list(group.producers) + list(group.depthwise):
        importance = filter_importance(producer, mode)
        if importance.numel() != group.width:
            return None
        votes.append(importance / importance.max().clamp(min=1e-12))
    if not votes:
        return None
    return torch.stack(votes).sum(dim=0)


def select_group_survivors(group, compression_rate: float,
                           mode: Optional[str] = None) -> Optional[torch.Tensor]:
    """Channel indices to retain for a whole coupled group."""
    importance = group_importance(group, mode)
    if importance is None:
        return None

    alive = torch.nonzero(importance > 0, as_tuple=False).flatten()
    if alive.numel() == 0:
        return torch.zeros(1, dtype=torch.long, device=importance.device)

    target = target_width(alive.numel(), compression_rate)
    best = torch.topk(importance[alive], k=target).indices
    return torch.sort(alive[best]).values


def _replay_consumer_indices(old_units, new_units, device):
    """Map post-prune (token, origin) channel order onto pre-prune input indices."""
    if not old_units or new_units is None:
        return None
    index = {unit: i for i, unit in enumerate(old_units)}
    kept = [index.get(unit) for unit in new_units]
    if any(i is None for i in kept):
        return None
    if not kept:
        kept = [0]
    return torch.tensor(kept, dtype=torch.long, device=device)


def _survivors_of_width(group, k: int, device, mode: Optional[str] = None) -> Optional[torch.Tensor]:
    importance = group_importance(group, mode)
    if importance is None:
        return None
    alive = torch.nonzero(importance > 0, as_tuple=False).flatten()
    if alive.numel() == 0:
        return torch.zeros(1, dtype=torch.long, device=importance.device)
    k = max(1, min(int(k), int(alive.numel()) - (1 if alive.numel() > 1 else 0)))
    if alive.numel() == 1:
        return alive
    best = torch.topk(importance[alive], k=k).indices
    return torch.sort(alive[best]).values


def _producer_keep_dict(group, keep_idx):
    kept = [int(i) for i in keep_idx.detach().cpu().tolist()]
    return {id(module): kept for module in list(group.producers) + list(group.depthwise)}


def prune_group_structurally(model_with_rows, group, keep_idx: torch.Tensor,
                             mode: Optional[str] = None) -> bool:
    """
    Shrink every layer tied to a coupled channel group in one consistent edit.

    All producers of the group (a residual block's ``conv2`` together with whatever feeds
    the shortcut) drop the same channel indices, the normalisations over that dimension are
    resized, and every consumer's input dimension is sliced to match. This is what allows a
    residual-coupled convolution to actually shrink instead of merely being masked.

    ShuffleNet channel-shuffle is a permutation of the *current* width, so consumer slices
    are taken from a replay of the FX layout with the kept producer origins, not by deleting
    indices from the pre-prune permutation. Nearby keep-counts are tried when a candidate
    would leave a shuffle/chunk with an odd channel count.

    Returns:
        bool: False when the edit cannot be expressed (unexpected widths); the model is left
              untouched because all replacements are prepared before any is applied.
    """
    if not group.prunable or keep_idx.numel() == group.width:
        return False

    # A later ShuffleNet chunk sees only a subset of this group. One such consumer
    # (MiniShuffle's head) can be resized by replaying the shuffle; a chain of
    # them desynchronizes keep-counts from the real cat/shuffle widths, so mask.
    partial_views = sum(
        1 for ref in group.consumers
        if ref.positions and len(ref.positions) != group.width)
    if partial_views > 1:
        return False

    model = model_with_rows.model
    new_units = {}
    if partial_views == 1:
        target_k = int(keep_idx.numel())
        chosen = None
        for k in [target_k] + [k for delta in range(1, 9) for k in (target_k + delta, target_k - delta)]:
            if k < 1 or k >= group.width:
                continue
            trial = keep_idx if k == target_k else _survivors_of_width(group, k, keep_idx.device, mode)
            if trial is None:
                continue
            flag, units = [], {}
            replayed = channel_groups.build_channel_groups(
                model, producer_keep=_producer_keep_dict(group, trial),
                input_units_out=units, shuffle_ok_out=flag)
            if replayed is not None and flag and flag[0]:
                chosen = trial
                new_units = units
                break
        if chosen is None:
            return False
        keep_idx = chosen

    index_of = {id(layer): idx for idx, layer in enumerate(model_with_rows.all_layers)}
    edits: dict = {}

    def stage(module, out_idx=None, in_idx=None) -> bool:
        if id(module) not in index_of:
            return False
        current_out, current_in = edits.get(id(module), (None, None))
        edits[id(module)] = (out_idx if out_idx is not None else current_out,
                             in_idx if in_idx is not None else current_in)
        return True

    for producer in group.producers:
        if layer_width(producer) != group.width or not stage(producer, out_idx=keep_idx):
            return False

    for module in group.depthwise:
        if layer_width(module) != group.width or not stage(module, out_idx=keep_idx):
            return False

    for ref in group.consumers:
        consumer = ref.module
        kept = _replay_consumer_indices(ref.units, new_units.get(id(consumer)), keep_idx.device)
        if kept is None:
            kept = surviving_input_channels(ref, group.width, keep_idx)

        if isinstance(consumer, nn.Conv2d):
            if consumer.in_channels != ref.total or not stage(consumer, in_idx=kept):
                return False
        else:
            in_idx = (kept if consumer.in_features == ref.total
                      else _expand_indices_for_flatten(kept, ref.total, consumer.in_features))
            if in_idx is None or not stage(consumer, in_idx=in_idx):
                return False

    norm_edits = []
    norm_slices = {}
    for ref in group.norms:
        norm = ref.module
        if norm.num_features != ref.total or id(norm) not in index_of:
            return False
        kept = _replay_consumer_indices(ref.units, new_units.get(id(norm)), keep_idx.device)
        if kept is None:
            kept = surviving_input_channels(ref, group.width, keep_idx)
        norm_edits.append((index_of[id(norm)], _clone_norm(norm, kept)))
        group_channels = set(int(p) for p in ref.positions)
        norm_slices[index_of[id(norm)]] = [
            j for j, old in enumerate(kept.detach().cpu().tolist()) if int(old) in group_channels]

    depthwise_ids = {id(m) for m in group.depthwise}
    replacements = []
    for module_id, (out_idx, in_idx) in edits.items():
        module = model_with_rows.all_layers[index_of[module_id]]
        if isinstance(module, nn.Conv2d):
            new_module = _clone_conv(module,
                                     out_idx if out_idx is not None else torch.arange(module.out_channels),
                                     in_idx,
                                     depthwise=module_id in depthwise_ids)
        else:
            new_module = _clone_linear(module,
                                       out_idx if out_idx is not None else torch.arange(module.out_features),
                                       in_idx)
        replacements.append((index_of[module_id], new_module))

    # P8 bookkeeping: which all_layers indices were rewritten and, for every consumer, which
    # positions of its *new* input read the group's surviving channels. reinit_group_edit
    # uses this to install NEON's "new layer" (fresh producers, reset norms, fresh consumer
    # input slices) instead of the surviving pretrained filters.
    consumer_slices = {}
    for ref in group.consumers:
        consumer = ref.module
        if id(consumer) not in edits:
            continue
        in_idx = edits[id(consumer)][1]
        if in_idx is None:
            continue
        group_inputs = set(int(p) for p in ref.positions)
        if not isinstance(consumer, nn.Conv2d) and consumer.in_features != ref.total:
            expanded = _expand_indices_for_flatten(
                torch.tensor(sorted(group_inputs), dtype=torch.long), ref.total, consumer.in_features)
            group_inputs = set(int(p) for p in expanded.tolist()) if expanded is not None else set()
        positions = [j for j, old in enumerate(in_idx.detach().cpu().tolist()) if int(old) in group_inputs]
        consumer_slices[index_of[id(consumer)]] = positions
    consumer_in_idx = {}
    consumer_group_positions = {}
    for ref in group.consumers:
        consumer = ref.module
        if id(consumer) not in edits or id(consumer) not in index_of:
            continue
        in_idx = edits[id(consumer)][1]
        if in_idx is None:
            continue
        consumer_in_idx[index_of[id(consumer)]] = [int(v) for v in in_idx.detach().cpu().tolist()]
        # Old input positions of *every* channel of this group inside the consumer's input
        # (C-PCA projects that whole slice; a concat consumer keeps its other slices).
        consumer_group_positions[index_of[id(consumer)]] = sorted(int(p) for p in ref.positions)
    group_edit = {
        "producers": sorted(index_of[id(m)] for m in group.producers if id(m) in edits),
        "depthwise": sorted(index_of[id(m)] for m in group.depthwise if id(m) in edits),
        "norms": norm_slices,
        "consumers": consumer_slices,
        "consumer_in_idx": consumer_in_idx,
        "consumer_group_positions": consumer_group_positions,
        "keep_idx": [int(v) for v in keep_idx.detach().cpu().tolist()],
        "old_width": int(group.width),
        "new_width": int(keep_idx.numel()),
    }

    edited_param_ids = []
    for idx, new_layer in replacements + norm_edits:
        model_with_rows.replace_layer(idx, new_layer)
        edited_param_ids.extend(id(param) for param in new_layer.parameters())
    model_with_rows.last_edited_param_ids = edited_param_ids
    model_with_rows.last_group_edit = group_edit
    return True


# --------------------------------------------------------------------------- P8: NEON layer replacement

def _kaiming_like(weight: torch.Tensor) -> torch.Tensor:
    """A fresh tensor shaped like ``weight`` drawn the way PyTorch would for a new layer."""
    fresh = torch.empty_like(weight)
    if weight.dim() >= 2:
        nn.init.kaiming_normal_(fresh, mode="fan_out" if weight.dim() == 4 else "fan_in",
                                nonlinearity="relu")
    else:
        fresh.zero_()
    return fresh


def reinit_group_edit(model_with_rows, edit: Optional[dict], scope: str = "group") -> dict:
    """
    NEON "layer replacement" on the group that ``prune_group_structurally`` just resized.

    ``scope="group"`` (NEON-source-literal) re-draws producers, norms and consumer input
    slices; ``scope="producers"`` (Gilad's oral wording) re-draws producers and norms only and
    leaves the consumers' surviving input slices to adapt by training.

    The structural prune installed modules that *keep* the surviving pretrained filters —
    the neuron-removal NEON explicitly rejected (Hirsch & Katz 2022, Sec. 3). This throws
    those weights away and leaves a randomly initialised layer of the new width in place:

    * producers / depthwise owners: full re-initialisation (kaiming, zero bias) — this is
      NEON's ``nn.Linear(in, new_size)``;
    * group norms: affine reset to (1, 0), running stats reset — NEON's fresh ``BatchNorm1d``;
    * consumers: the input slice that reads the group's channels is re-drawn (kaiming scale
      of the whole weight). When the consumer reads *only* this group (plain chains, residual
      streams) that is the whole weight — NEON's ``nn.Linear(new_size, out)``. A concat
      consumer (DenseNet) keeps the slices that read other groups.

    Returns a summary dict (counts) for the step record. No-op on ``None`` (masked / identity).
    """
    summary = {"reinit": False, "producers": 0, "norms": 0, "consumers_full": 0,
               "consumers_slice": 0, "params_reinit": 0, "scope": scope}
    if not edit:
        return summary
    consumer_items = (edit.get("consumers") or {}).items() if scope != "producers" else ()
    layers = model_with_rows.all_layers
    with torch.no_grad():
        for idx in list(edit.get("producers", [])) + list(edit.get("depthwise", [])):
            module = layers[idx]
            if not isinstance(module, (nn.Conv2d, nn.Linear)):
                continue
            module.weight.copy_(_kaiming_like(module.weight))
            summary["params_reinit"] += module.weight.numel()
            if module.bias is not None:
                module.bias.zero_()
                summary["params_reinit"] += module.bias.numel()
            summary["producers"] += 1
        norms = edit.get("norms") or {}
        norm_items = norms.items() if isinstance(norms, dict) else ((i, None) for i in norms)
        for idx, positions in norm_items:
            norm = layers[int(idx)]
            n_feat = int(getattr(norm, "num_features", 0) or 0)
            full = positions is None or len(positions) >= n_feat
            if full:
                if hasattr(norm, "reset_running_stats"):
                    norm.reset_running_stats()
                if getattr(norm, "affine", False):
                    norm.weight.fill_(1.0)
                    norm.bias.zero_()
                    summary["params_reinit"] += norm.weight.numel() + norm.bias.numel()
            else:
                # A norm over a concat sees this group as one slice; the other branches keep
                # their statistics (only the replaced channels are fresh).
                if not positions:
                    continue
                pos = torch.tensor(sorted(int(p) for p in positions), dtype=torch.long,
                                   device=norm.weight.device if getattr(norm, "affine", False)
                                   else norm.running_mean.device)
                if getattr(norm, "track_running_stats", False) and norm.running_mean is not None:
                    norm.running_mean[pos] = 0.0
                    norm.running_var[pos] = 1.0
                if getattr(norm, "affine", False):
                    norm.weight[pos] = 1.0
                    norm.bias[pos] = 0.0
                    summary["params_reinit"] += 2 * int(pos.numel())
            summary["norms"] += 1
        for idx, positions in consumer_items:
            module = layers[int(idx)]
            if not isinstance(module, (nn.Conv2d, nn.Linear)) or not positions:
                continue
            in_dim = module.weight.size(1)
            grouped = isinstance(module, nn.Conv2d) and module.groups > 1
            if grouped and len(positions) < module.in_channels:
                # weight dim 1 of a grouped conv is per-group; a partial input slice has no
                # column-wise image there. Leave the surviving weights (recipe-A behaviour
                # for this consumer) and say so.
                summary["consumers_skipped"] = summary.get("consumers_skipped", 0) + 1
                continue
            fresh = _kaiming_like(module.weight)
            if len(positions) >= in_dim or grouped:
                module.weight.copy_(fresh)
                if module.bias is not None:
                    module.bias.zero_()
                    summary["params_reinit"] += module.bias.numel()
                summary["consumers_full"] += 1
                summary["params_reinit"] += module.weight.numel()
            else:
                pos = torch.tensor(sorted(int(p) for p in positions), dtype=torch.long,
                                   device=module.weight.device)
                module.weight[:, pos] = fresh[:, pos]
                summary["consumers_slice"] += 1
                summary["params_reinit"] += module.weight[:, pos].numel()
    summary["reinit"] = summary["producers"] + summary["norms"] + summary["consumers_full"] + summary["consumers_slice"] > 0
    return summary


