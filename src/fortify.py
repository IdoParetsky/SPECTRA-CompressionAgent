"""
SPECTRA fortifications. On by default (SPECTRA_FORTIFY=1); set SPECTRA_FORTIFY=0 to disable.

When enabled:
  * Stem / narrow-width action masking (identity-only on fragile layers)
  * Post-warmup entropy coefficient anneal (AMC-style exploration decay)
  * Extra per-layer representation channels (depth, stem, coupling, width)

Always available (not gated): mid-run ``train_resume.pt`` save/load helpers used by the
agent so USR1 / preempt can warm-continue without a full cold start.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch.distributions import Categorical

import src.pruning as pruning

FORTIFY_TOKEN_DIM = 4  # relative_depth, is_stem, is_coupled, width_norm


def fortify_enabled() -> bool:
    raw = os.environ.get("SPECTRA_FORTIFY", "1").strip().lower()
    return raw in ("1", "true", "yes")


def budget_in_state() -> bool:
    """Broadcast remaining-param ratio as an extra token channel (default off)."""
    raw = os.environ.get("SPECTRA_BUDGET_IN_STATE", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def state_slack() -> bool:
    """
    Two extra token channels (default off): **accuracy slack** and **pass progress**.

    The NEON trichotomy is scored on the *cumulative* val Δacc against the origin
    (``NetworkEnv.step`` → ``compute_reward(new_acc, original_acc, …)``), so the optimal
    policy is "cut while the τ band has room, stop when it is spent". Until 13 Sep the
    state carried no trace of how much of the band was used, so no policy could implement
    that rule — the only state-free safe schedule is a mild one. Slack is
    ``clip((τ + Δacc_pp) / τ, −1, 1)`` (1 = untouched band, 0 = at τ, <0 = over); progress
    is ``actions_taken / (rows · passes)``. Pin ``SPECTRA_STATE_SLACK=1`` (new actors
    only: token width changes).
    """
    return _flag("SPECTRA_STATE_SLACK")


def accuracy_slack(delta_acc_pp: float, tau_pp: float) -> float:
    tau = max(float(tau_pp), 1e-6)
    return max(-1.0, min(1.0, (tau + float(delta_acc_pp)) / tau))


def algo() -> str:
    """``SPECTRA_ALGO``: ``a2c`` (historical one-episode-per-update) or ``ppo``."""
    raw = os.environ.get("SPECTRA_ALGO", "a2c").strip().lower()
    return "ppo" if raw == "ppo" else "a2c"


def ppo_episodes_per_update() -> int:
    return max(1, int(os.environ.get("SPECTRA_PPO_EPISODES", "4")))


def ppo_epochs() -> int:
    return max(1, int(os.environ.get("SPECTRA_PPO_EPOCHS", "4")))


def ppo_clip() -> float:
    return float(os.environ.get("SPECTRA_PPO_CLIP", "0.2"))


def ppo_gae_lambda() -> float:
    return float(os.environ.get("SPECTRA_PPO_GAE_LAMBDA", "0.95"))


def ppo_target_kl() -> float:
    """Stop the PPO epoch loop early once approx-KL exceeds this (0 disables)."""
    return float(os.environ.get("SPECTRA_PPO_TARGET_KL", "0.03"))


def ppo_value_coef() -> float:
    return float(os.environ.get("SPECTRA_PPO_VALUE_COEF", "0.5"))


def ppo_warmup_episodes() -> int:
    """Uniform-action episodes before the first PPO update (critic / return-scale warm-up)."""
    return max(0, int(os.environ.get("SPECTRA_PPO_WARMUP_EPISODES", "0")))


def agent_lr(default: float) -> float:
    """
    Optimiser lr for the actor/critic. ``--learning_rate`` also sets the fine-tune Adam lr
    (ClassificationHandler), so the agent gets its own knob: ``SPECTRA_AGENT_LR``.
    """
    raw = os.environ.get("SPECTRA_AGENT_LR", "").strip()
    return float(raw) if raw else float(default)


def encoder_dropout() -> float:
    """Dropout inside the trainable state encoder (``SPECTRA_ENCODER_DROPOUT``, default 0.1)."""
    raw = os.environ.get("SPECTRA_ENCODER_DROPOUT", "").strip()
    return float(raw) if raw else 0.1


def policy_head_zero_init() -> bool:
    """Zero the actor's last Linear so the initial policy is exactly uniform (default off)."""
    return _flag("SPECTRA_POLICY_HEAD_ZERO_INIT")


def train_ft_epochs():
    """
    Fine-tune epoch cap used **only** in ``AGENT_TRAIN`` mode (``SPECTRA_TRAIN_FT_EPOCHS``).

    TEST keeps ``--num_epochs`` (40) for every method. A shorter recovery during policy
    training buys 3–4× more episodes per GPU-day; it is pessimistic w.r.t. TEST (the policy
    sees less recovery than it will get), which errs on the conservative side.
    """
    raw = os.environ.get("SPECTRA_TRAIN_FT_EPOCHS", "").strip()
    return int(raw) if raw else None


def train_ft_patience():
    raw = os.environ.get("SPECTRA_TRAIN_FT_PATIENCE", "").strip()
    return int(raw) if raw else None


# ---------------------------------------------------------------- v3 (16 Sep): state group-cost

STATE_GROUPCOST_DIM = 4  # group param share, group MAC share, owner-count share, cuts this episode


def state_groupcost() -> bool:
    """
    Four extra token channels per layer (default off): the **group cost** of cutting it.

    A residual/concat/depthwise tie makes several layers share one channel dimension; on a
    CIFAR ResNet one stream is owned by 9–10 rows. Two layers with identical local statistics
    can differ by an order of magnitude in what pruning them actually removes from the whole
    net. v2 exposed that only for the *target* row (action-cost slots). Per layer this adds:
    param share of the layer's group (all producers + consumers' slices), MAC share of the
    group, owner count / max owner count, and cuts already applied to that group this
    episode (``min(1, n/2)``). Pin ``SPECTRA_STATE_GROUPCOST=1`` (new actors only).
    """
    return _flag("SPECTRA_STATE_GROUPCOST")


def train_tau(default: float) -> float:
    """
    τ used for the reward and the slack channel **in AGENT_TRAIN mode only**
    (``SPECTRA_TRAIN_TAU``). Both are τ-relative, so a stricter training band is a curriculum
    that makes the band edge reachable on robust train nets (v2: 2.5 % of steps over budget).
    Default off = ``--allowed_acc_reduction``.
    """
    raw = os.environ.get("SPECTRA_TRAIN_TAU", "").strip()
    return float(raw) if raw else float(default)


# ---------------------------------------------------------------- v4-1 (16 Sep): factored rate x ranking head

def factored_head() -> bool:
    """
    ``SPECTRA_FACTORED_HEAD=1`` (V4-1): the actor carries two heads — rate over
    ``--compression_rates`` and ranking over ``--ranking_menu`` — and an action is the pair.
    Grows the criterion menu (L1, FPGM, BN-scale, SVD, Taylor) without a 13-way softmax: each
    head sees every sample and correlated criteria stop diluting credit. Off = v2/v3 actors
    unchanged (single Categorical over ``(rate, ranking)`` pairs or rates).
    """
    return _flag("SPECTRA_FACTORED_HEAD")


def is_factored_dist(dist) -> bool:
    return hasattr(dist, "rate") and hasattr(dist, "rank") and hasattr(dist, "log_prob")


# ---------------------------------------------------------------- v10 (4 Oct): fixed-target episodes
#
# Ledger §200: inside the τ band the trained reward pays each cut its size whatever it costs, so
# every TESTed actor learned "the largest cut at every decision" (M1-neg = uniform 0.8 vs mild's
# uniform 0.9). A0 (§201 / §204 / §205): at equal kept parameters a sensitivity-guided allocation
# beats uniform by 1.6–8 pp on both ResNet-56 cells after a 40-epoch recovery. v10 asks the agent
# for that allocation directly, as AMC (He et al., ECCV 2018) does: each episode draws a target
# keep, the walk ends when the network reaches it, and the return is the val accuracy there.
# Ido's GO 4 Oct 19:23 ("fixed_target"). All default off.

STATE_TARGET_DIM = 2  # target keep, share of the required cut still to do
STATE_SENS_DIM = 2    # owning group's sensitivity: log-ratio to the net's median, percentile


def fixed_target() -> bool:
    """
    ``SPECTRA_FIXED_TARGET=1``: fixed-target episodes (block comment above).

    * A target keep is drawn per AGENT_TRAIN episode (``target_keep_range``); eval reads it from
      ``SPECTRA_EVAL_SIZE_MATCH=param:<keep>``. Two state channels carry it (``target_channels``).
    * A cut that would take the network below the target is narrowed to the mildest keep rate
      that still reaches it, and the episode ends there.
    * Each step's reward is the change in val accuracy (pp), so the return is the val Δacc at the
      target. An episode that runs out of passes above its target loses
      ``target_miss_penalty`` pp per percentage point of parameters missed.

    Changes the token width: pin it (new actors only).
    """
    return _flag("SPECTRA_FIXED_TARGET")


def fixed_target_metric() -> str:
    """
    ``SPECTRA_FIXED_TARGET_METRIC=param`` (default) or ``flop``: what a fixed-target episode's keep is measured in.
    Under ``flop`` eval reads the flop ``SPECTRA_EVAL_SIZE_MATCH`` / ``SPECTRA_EVAL_SIZE_POINTS``, the landing
    bisects on the previewed MACs and the walk ends at the kept MACs (``utils.calc_flops``). Eval-only: not a
    policy contract key, so v10's pinned ``policy_config`` cannot override it; the training draw
    (``target_keep_range``) is untouched.
    """
    raw = os.environ.get("SPECTRA_FIXED_TARGET_METRIC", "").strip().lower() or "param"
    name = {"flops": "flop", "mac": "flop", "macs": "flop", "params": "param", "parameters": "param"}.get(raw, raw)
    if name not in ("param", "flop"):
        raise ValueError(f"SPECTRA_FIXED_TARGET_METRIC={raw!r}: expected param or flop")
    return name


def _float_list(raw: str):
    return [float(x) for x in raw.replace(",", ":").replace(";", ":").split(":") if x.strip()]


def target_keep_range() -> Tuple[float, float]:
    """``SPECTRA_TARGET_KEEP_RANGE=lo:hi`` (default 0.35:0.85): train targets, uniform per episode."""
    raw = os.environ.get("SPECTRA_TARGET_KEEP_RANGE", "").strip() or "0.35:0.85"
    values = sorted(_float_list(raw))
    lo, hi = (values[0], values[-1]) if values else (0.35, 0.85)
    return max(0.05, lo), min(0.99, hi)


def target_miss_penalty() -> float:
    """
    Return lost per percentage point of parameters an episode ends above its target
    (``SPECTRA_TARGET_MISS_PENALTY``, default 2): missing by 5 % of the network costs 10 pp.
    """
    raw = os.environ.get("SPECTRA_TARGET_MISS_PENALTY", "").strip()
    return float(raw) if raw else 2.0


def target_probe_keeps() -> Tuple[float, ...]:
    """Probe targets under ``SPECTRA_PROBE_SCORE=target`` (``SPECTRA_TARGET_PROBE_KEEPS``, default 0.8:0.6:0.4)."""
    raw = os.environ.get("SPECTRA_TARGET_PROBE_KEEPS", "").strip() or "0.8:0.6:0.4"
    return tuple(v for v in _float_list(raw) if 0.0 < v < 1.0)


def target_channels(kept: float, target: float) -> list:
    """
    ``[target keep, share of the required cut still to do]`` for the state.

    The share is ``(kept − target) / (1 − target)``: 1 at reset, 0 at the target, clipped to [−1, 1].
    """
    t = min(max(float(target), 0.0), 1.0)
    remaining = (float(kept) - t) / max(1.0 - t, 0.05)
    return [t, max(-1.0, min(1.0, remaining))]


def target_score(delta_pp: float, kept: float, target: float) -> float:
    """
    An episode's fixed-target return: val Δacc (pp) where it ended, minus the miss penalty.
    Any miss counts: a free margin above the target would pay an actor to idle just short of it,
    and that walk has no size point at TEST.
    """
    miss = max(0.0, float(kept) - float(target))
    return float(delta_pp) - target_miss_penalty() * miss * 100.0


def state_sens() -> bool:
    """
    ``SPECTRA_STATE_SENS=1``: two per-layer channels with the sensitivity of the coupled group the
    layer produces (``src/group_sensitivity.py``), measured once per episode on the origin.
    Changes the token width: pin it (new actors only).
    """
    return _flag("SPECTRA_STATE_SENS")


# ---------------------------------------------------------------- v5 P8 (18 Sep): NEON layer replacement
#
# Hirsch & Katz 2022, Sec. 3 "Layer replacement": rather than removing neurons, NEON generated
# a *new* layer of the desired width (l'_i = a_t * W_{l_i}), initialised randomly, installed
# it, froze every other layer and trained the new module until convergence, then refreshed
# the feature maps before the next state. Upstream NEON_NetworkEnv.py: --prune False built a
# fresh nn.Linear(in, new_size) *and* a fresh nn.Linear(new_size, out) for the consumer, plus a
# fresh BatchNorm1d; is_learn_new_layers_only kept exactly those modules trainable
# (build_parameters_to_freeze returns the *trainable* ids — the name is inverted) and
# train_model ran up to num_epoch with patience 10 on the train loss, restoring the best
# state. SPECTRA's live --prune keeps the surviving filters (the method NEON rejected) and
# fine-tunes the full net (recipe A). The flags below put NEON-C back for CNN *groups*:
#
#   recipe A    keep remaining filters, full-net FT                      (live default)
#   recipe B    keep remaining filters, edited group only                (--train_compressed_layer_only=True; 0/32 OK, §12)
#   recipe C-G  SPECTRA_FT_REINIT_EDITED=1: reinit the edited group (producers at the new width,
#               group BN reset, consumers' input slices for the group's channels), freeze the
#               rest, train the edited set until the *val* accuracy plateaus  (Gilad-literal)
#   recipe C-G+ SPECTRA_FT_REINIT_THEN_POLISH=1: C-G, then a short full-net low-LR polish
#               (assigned SPECTRA CNN method; residual adds and BN make the frozen rest not
#               independent of the fresh group the way a dense stem is)
#
# All default off; v2/v3/V4 replays are byte-identical. Identity (rate 1.0) skips prune and FT
# under every recipe. Masked fallbacks (no structural edit) have no new module to reinit and
# fall back to recipe A for that step (recorded as reinit=False).

FT_RECIPES = ("A", "B", "C-G", "C-G+")


def ft_reinit_edited() -> bool:
    """``SPECTRA_FT_REINIT_EDITED=1`` — NEON-C on CNN groups (recipe C-G), default off.

    The value ``pca`` is not this flag. It selects C-PCA (``ft_pca_reinit``), which
    keeps recipe A's full-net fine-tune and only changes how the new weights are built.
    """
    return _flag("SPECTRA_FT_REINIT_EDITED")


def ft_pca_reinit() -> bool:
    """``SPECTRA_FT_REINIT_EDITED=pca`` — principal-direction replacement (C-PCA), default off."""
    return os.environ.get("SPECTRA_FT_REINIT_EDITED", "").strip().lower() == "pca"


def ft_lsq_consumers() -> bool:
    """``SPECTRA_FT_LSQ_CONSUMERS=1`` — least-squares refit of consumer kernels (A-LSQ), default off."""
    return _flag("SPECTRA_FT_LSQ_CONSUMERS")


def ft_bn_recal() -> bool:
    """``SPECTRA_FT_BN_RECAL=1`` — reset and re-estimate BatchNorm running stats after a cut, default off."""
    return _flag("SPECTRA_FT_BN_RECAL")


def ft_calib_batches(default: int = 2) -> int:
    """Train batches used to fit A-LSQ / C-PCA (``SPECTRA_FT_CALIB_BATCHES``, default 2)."""
    return max(1, _env_int_or("SPECTRA_FT_CALIB_BATCHES", default))


def action_menu() -> str:
    """``rates`` (default) or ``budget`` (``SPECTRA_ACTION_MENU``).

    Under ``budget``, a rate in ``(0, 1)`` is the fraction of the *whole network's*
    parameters to remove through the current group, and a negative rate is STOP.
    """
    raw = os.environ.get("SPECTRA_ACTION_MENU", "rates").strip().lower()
    return "budget" if raw == "budget" else "rates"


def is_stop_rate(rate) -> bool:
    """True when this action ends the episode. Only under the budget menu, and only if rate < 0."""
    try:
        value = float(rate)
    except (TypeError, ValueError):
        return False
    return action_menu() == "budget" and value < 0.0


def budget_keep_rate(group_param_fraction: float, remove_network_fraction: float) -> float:
    """Map "remove this fraction of the network via this group" onto a layer keep-rate.

    A group that owns 10% of the parameters, asked to remove 2% of the network, keeps
    80% of its channels. Asking for more than the group owns keeps nothing (rate 0).
    A group that owns nothing, or a zero request, stays at rate 1 (identity).
    """
    owned = float(group_param_fraction)
    remove = float(remove_network_fraction)
    if remove <= 0.0 or owned <= 1e-12:
        return 1.0
    cut = min(1.0, remove / owned)
    return max(0.0, 1.0 - cut)


# Under the budget menu a request that would remove the whole group (or more) is not a
# legal cut: it is masked, never rounded down to one channel.
BUDGET_MIN_KEEP = 0.05


def stop_reward_scale(default: float = 100.0) -> float:
    """
    Multiplier on the slack-weighted in-band area paid to STOP (``SPECTRA_STOP_REWARD_SCALE``).
    Area is (fraction of the network removed) × (slack / τ); the per-step in-band reward is
    ρ in percentage points, so ×100 puts STOP in the same units. 0 makes STOP a free exit.
    """
    return _env_float_or("SPECTRA_STOP_REWARD_SCALE", default)


# A budget action whose smallest realisable cut (one channel of the group) removes more than
# this multiple of the request is infeasible: the env must not spend 12 % of the net on a 1 % ask.
BUDGET_OVERSHOOT_TOLERANCE = 1.5


def width_ladder_max() -> int:
    """
    ``SPECTRA_WIDTH_LADDER=<W>`` (V7 §3.6; default 0 = off): on a group at most ``W`` channels
    wide, a rate means a channel count instead of a fraction — the number of channels it would
    remove from a ``LADDER_REFERENCE_WIDTH``-wide group (0.9 → 1, 0.8 → 2, 0.7 → 3).

    With ``round`` and the one-channel minimum of :func:`pruning.target_width`, 0.9 and 0.8 both
    remove exactly one channel on every group 3–7 channels wide, so two menu entries are one
    action there. The ladder keeps them distinct. With ``W <= 15`` it never changes a 0.9 cut
    (0.9 already removes exactly one channel from every group narrower than 16), so the ``mild``
    walk is unchanged by construction; only harsher entries and the actor's menu change.
    Implies :func:`action_dedupe`. Pinned in ``policy_config``.
    """
    return max(0, _env_int_or("SPECTRA_WIDTH_LADDER", 0))


LADDER_REFERENCE_WIDTH = 10


def action_dedupe() -> bool:
    """
    ``SPECTRA_ACTION_DEDUPE=1`` (default off; implied by the ladder): when two non-identity
    entries realise the same width on the current group, only the one with the lowest nominal
    rate stays legal. With a 0.95 entry this is what makes 0.95 exist only where it is a finer
    cut than 0.9 (groups ≥ 16 channels wide); below that it is masked as a duplicate of 0.9, so
    the ``mild`` picker keeps its 0.9 and the actor has no duplicate logits.
    """
    return _flag("SPECTRA_ACTION_DEDUPE") or width_ladder_max() > 0


def ladder_keep_rate(rate: float, width: Optional[int]) -> Optional[float]:
    """Keep rate the ladder applies for ``rate`` on a ``width``-wide group; ``None`` = not a ladder row.

    ``0.0`` means the ladder asks for more channels than the group has (infeasible).
    """
    lim = width_ladder_max()
    value = float(rate)
    if lim <= 0 or width is None or not 0.0 < value < 1.0:
        return None
    w = int(width)
    if w <= 1 or w > lim:
        return None
    removed = LADDER_REFERENCE_WIDTH - pruning.target_width(LADDER_REFERENCE_WIDTH, value)
    kept = w - removed
    return kept / float(w) if kept >= 1 else 0.0


def effective_rates(compression_rates: Dict[int, float], group_param_fraction: float,
                    group_width: Optional[int] = None) -> Dict[int, Tuple[float, bool, bool]]:
    """
    ``{action index: (keep rate the env will apply, is_stop, feasible)}`` for the current group.

    ``rates`` menu: identity mapping, every action feasible, nothing is STOP — unless the width
    ladder (:func:`width_ladder_max`) remaps a narrow group or :func:`action_dedupe` masks an
    entry that realises the same width as a harsher-nominal one (both need ``group_width``).
    ``budget`` menu (``SPECTRA_ACTION_MENU=budget``): a value ≥ 1 is identity; a negative
    value is STOP (identity step that ends the episode); a value in (0, 1) is "remove this
    fraction of the *network's* parameters through this group" and maps onto a keep rate
    via :func:`budget_keep_rate`. Infeasible = the request exceeds what the group owns
    (keep rate below ``BUDGET_MIN_KEEP``), or — when ``group_width`` is known — one channel of
    the group already removes more than ``BUDGET_OVERSHOOT_TOLERANCE`` × the request (the
    realised cut would not be the action the agent asked for). One mapping feeds the env
    step, the legal mask and the action-cost slots, so the three never disagree.
    """
    out: Dict[int, Tuple[float, bool, bool]] = {}
    budget = action_menu() == "budget"
    per_channel = None
    if group_width is not None and int(group_width) > 0:
        per_channel = float(group_param_fraction) / float(group_width)
    for idx, raw in compression_rates.items():
        value = float(raw)
        if not budget:
            laddered = ladder_keep_rate(value, group_width)
            if laddered is None:
                out[idx] = (value, False, True)
            else:
                out[idx] = (laddered if laddered > 0.0 else value, False, laddered > 0.0)
        elif value < 0.0:
            out[idx] = (1.0, True, True)
        elif value >= 1.0:
            out[idx] = (1.0, False, True)
        else:
            keep = budget_keep_rate(group_param_fraction, value)
            feasible = keep >= BUDGET_MIN_KEEP
            if feasible and per_channel is not None and per_channel > BUDGET_OVERSHOOT_TOLERANCE * value:
                feasible = False
            out[idx] = (keep, False, feasible)
    if not budget and action_dedupe() and group_width is not None and int(group_width) > 1:
        w = int(group_width)
        owner_of_width: Dict[int, int] = {}
        for idx in sorted(out, key=lambda i: float(compression_rates[i])):
            keep, is_stop, feasible = out[idx]
            if is_stop or not feasible or not 0.0 < float(keep) < 1.0:
                continue
            realised = pruning.target_width(w, float(keep))
            if realised in owner_of_width:
                out[idx] = (keep, False, False)
            else:
                owner_of_width[realised] = idx
    return out


def protect_streams() -> bool:
    """
    ``SPECTRA_PROTECT_STREAMS=1`` (default off): identity on every row whose channel group has
    more than one producer — a residual stream (stem / downsample + every ``conv2`` it is added
    to, MobileNet-v2 projections). Only block-internal channels are cut. This is Li et al.'s
    ResNet rule (ICLR 2017; ``res56prune.py`` prunes only the first conv of each block, never
    the one whose output meets the shortcut), without their per-target skip lists and stage
    rates. VGG / DenseNet groups have one producer and are unaffected. Pinned in ``policy_config``.
    """
    return _flag("SPECTRA_PROTECT_STREAMS")


def is_residual_stream(group) -> bool:
    """A group whose channel dimension is written by more than one producer (added streams)."""
    return group is not None and len(getattr(group, "producers", []) or []) > 1


def eval_rollback() -> bool:
    """
    ``SPECTRA_EVAL_ROLLBACK=1`` (TRAJ, heuristic policies; default off): a cut whose recovered
    **val** Δacc leaves −τ is undone — the pre-cut model is restored and the group is locked for
    the rest of the walk — and the walk goes on with the next row. No test score is read to
    decide. It measures how deep a *safe* schedule can go with this menu and recovery: an upper
    bound for any policy that only sees the state before the cut.
    """
    return _flag("SPECTRA_EVAL_ROLLBACK")


def eval_size_match() -> Optional[Tuple[str, float]]:
    """
    ``SPECTRA_EVAL_SIZE_MATCH=flop:0.39`` or ``param:0.42`` (TRAJ only; default off): label the
    first trajectory point at or below that fraction kept as ``size_match`` and end the walk
    there. That is the published-size row printed beside a paper's number (DepGraph R56 2.57×
    FLOPs ≈ 0.39 kept; OCSPruner R56 ≈ 0.42 params), reported even when val left the band.
    VGG-16 C10 is matched on FLOPs, because mild keeps params ≈ FLOPs and the papers publish
    both: HRank 0.465 FLOPs / 0.171 params kept, OCSPruner 0.212 FLOPs / 0.137 params. Set
    ``SPECTRA_EVAL_PASSES`` high enough for the walk to reach it (mild needs 10 on VGG-16).
    """
    raw = os.environ.get("SPECTRA_EVAL_SIZE_MATCH", "").strip().lower()
    if not raw or ":" not in raw:
        return None
    kind, _, value = raw.partition(":")
    kind = kind.strip()
    if kind in ("flops", "mac", "macs"):
        kind = "flop"
    if kind in ("params", "parameters"):
        kind = "param"
    if kind not in ("flop", "param"):
        return None
    try:
        target = float(value)
    except ValueError:
        return None
    return (kind, target) if 0.0 < target < 1.0 else None


def eval_size_points() -> Tuple[Tuple[str, float], ...]:
    """
    ``SPECTRA_EVAL_SIZE_POINTS=param:0.8,0.6`` (or ``flop:``; TRAJ only; default off): label the
    first trajectory point at or below each fraction kept as ``size_param0.80`` … without ending
    the walk. A readout fixed before the run, so it does not move with where a flat, noisy val
    curve happens to cross −τ; quoted even when val has left the band, and captioned so.
    ``both:<FLOPs kept>,<params kept>`` (two budgets, ``src/two_budget.py``) is one point with the pair as its target,
    labelled ``size_both0.20_0.15``: the first point at or below both (``size_point_reached``).
    """
    raw = os.environ.get("SPECTRA_EVAL_SIZE_POINTS", "").strip().lower()
    if ":" not in raw:
        return ()
    kind, _, values = raw.partition(":")
    kind = {"flops": "flop", "mac": "flop", "macs": "flop",
            "params": "param", "parameters": "param"}.get(kind.strip(), kind.strip())
    if kind == "both":  # two budgets (src/two_budget.py, default off): one point, both:<FLOPs kept>,<params kept>
        try:
            flop, param = (float(value) for value in values.split(","))
        except ValueError:
            raise ValueError(f"SPECTRA_EVAL_SIZE_POINTS={raw!r}: expected both:<FLOPs kept>,<params kept>") from None
        if not (0.0 < flop < 1.0 and 0.0 < param < 1.0):
            raise ValueError(f"SPECTRA_EVAL_SIZE_POINTS={raw!r}: both fractions must lie in (0, 1)")
        return (("both", (flop, param)),)
    if kind not in ("flop", "param"):
        return ()
    targets = []
    for value in values.split(","):
        try:
            target = float(value)
        except ValueError:
            continue
        if 0.0 < target < 1.0 and target not in targets:
            targets.append(target)
    return tuple((kind, t) for t in sorted(targets, reverse=True))


def size_point_label(kind: str, target: float) -> str:
    if kind == "both":  # two budgets: ``target`` is (FLOPs kept, params kept)
        return f"size_both{float(target[0]):.2f}_{float(target[1]):.2f}"
    return f"size_{kind}{float(target):.2f}"


def size_point_text(kind: str, target) -> str:
    """A size point as its flag names it: ``flop:0.2``, or ``both:0.2,0.15`` for a two-budget point."""
    if kind == "both":
        return f"both:{float(target[0]):g},{float(target[1]):g}"
    return f"{kind}:{target:g}"


def size_point_reached(point, kind: str, target) -> bool:
    """Whether a trajectory point is at or below a size point: its ``kind`` fraction is at most ``target``. A
    two-budget point (``both``, ``(F, P)``) reads the walk's own measure of both budgets, which the runner writes on
    every point under ``SPECTRA_ALLOC_BUDGET=both`` (``two_budget.capture``: at most F exactly when the FLOPs are at
    most F and the params at most the walk's params cap); a point without it is not there."""
    if kind == "both":
        return point.get("both") is not None and float(point["both"]) <= float(target[0]) + 1e-12
    return float(point[kind]) <= float(target) + 1e-12


def select_size_points(points, targets) -> Dict[str, Optional[dict]]:
    """First recorded point at or below each ``(kind, target)``; ``None`` if the walk never got there."""
    pts = list(points or [])
    return {size_point_label(kind, target): next(
        (p for p in pts if size_point_reached(p, kind, target)), None)
        for kind, target in targets}


def both_targets(label: str) -> dict:
    """``{"flop_target": F, "param_target": P}`` when ``label`` names this job's ``both:F,P`` size point (or its
    ``+scratch`` twin), else ``{}``: what ``eval_traj_final_ft`` records beside the landed ``param`` and ``flop``."""
    for kind, target in eval_size_points():
        if kind == "both" and str(label).split("+", 1)[0] == size_point_label(kind, target):
            return {"flop_target": float(target[0]), "param_target": float(target[1])}
    return {}


def alloc_both() -> bool:
    """``SPECTRA_ALLOC_BUDGET=both`` (two budgets, ``src/two_budget.py``; phase A, 1 Dec 2026; default off): the alloc
    walk's plan lands on a FLOPs fraction and on a params fraction (``SPECTRA_ALLOC_PARAMS_TARGET``) together, and
    the fixed-target walk ends at the first network at or below both. ``alloc_walk.budget`` reads it as the FLOPs
    budget; every hook of the second budget asks this first, so nothing of it runs or is imported when it is off."""
    return os.environ.get("SPECTRA_ALLOC_BUDGET", "").strip().lower() == "both"


def eval_final_ft_epochs() -> int:
    """
    ``SPECTRA_EVAL_FINAL_FT_EPOCHS=<E>`` (TRAJ TEST; default 0 = off): after the walk, fine-tune a
    copy of ``val_best`` and of every ``SPECTRA_EVAL_SIZE_POINTS`` point for ``E`` epochs with one
    fixed recipe — SGD momentum 0.9, lr :func:`eval_final_ft_lr`, wd 5e-4, cosine to 0, CIFAR
    crop+flip, no early stop — and print ``[eval] TRAJ final_ft``. The walk still recovers every
    cut with its short per-step recipe; published CIFAR pruning numbers include this long final
    fine-tune (DepGraph, PruningBench: ~100 SGD epochs), SPECTRA's TRAJ rows so far did not.
    """
    return max(0, _env_int_or("SPECTRA_EVAL_FINAL_FT_EPOCHS", 0))


def eval_ft_trace() -> int:
    """``SPECTRA_EVAL_FT_TRACE=<K>`` (TRACE, default 0 = off): during the final fine-tune, read val accuracy and
    loss at step 0, after every K-th optimizer step and at the last step, with the train loss and gradient norm
    since the previous read and each convolution's relative weight movement; one ``eval_ft_trace`` record and one
    ``[eval] FT_TRACE`` line per read (:mod:`src.ft_trace`). Reads save and restore every random state and each
    module's train/eval flag, so training is unchanged. Val only, never TEST."""
    return max(0, _env_int_or("SPECTRA_EVAL_FT_TRACE", 0))


def eval_ft_nap() -> bool:
    """``SPECTRA_EVAL_FT_NAP=1`` (NAP, queue row NAPJ; default off, and only the value ``1`` turns it on): the
    NAP2-v2 logger rides TRACE's hook along the final fine-tune, so it needs ``SPECTRA_EVAL_FT_TRACE`` > 0 (without
    it the flag is ignored with one line). One ``eval_ft_nap0`` record at the cut, one ``eval_ft_nap`` record and one
    ``[eval] FT_NAP`` line per scheduled read, and one array file per run (:mod:`src.ft_nap`). Its reads save and
    restore every random state and each module's train/eval flag, and its step-0 work runs on copies, so training
    is unchanged. Val and train images only, never TEST."""
    return os.environ.get("SPECTRA_EVAL_FT_NAP", "").strip() == "1"


def eval_final_ft_lr() -> float:
    return max(1e-6, _env_float_or("SPECTRA_EVAL_FINAL_FT_LR", 0.01))


def eval_final_ft_schedule() -> str:
    """
    ``SPECTRA_EVAL_FINAL_FT_SCHEDULE``: "" (default) = cosine from the peak, stepped per epoch;
    ``warmcos`` = linear warmup over :func:`eval_final_ft_warmup` epochs to the peak, then cosine per
    batch. A large peak with ~30 % warmup is the 1-cycle retraining shape of Le & Hua (ICLR 2021).
    """
    name = os.environ.get("SPECTRA_EVAL_FINAL_FT_SCHEDULE", "").strip().lower()
    if name not in ("", "warmcos"):
        raise ValueError(f"SPECTRA_EVAL_FINAL_FT_SCHEDULE={name!r}: expected '' or 'warmcos'")
    return name


def eval_final_ft_warmup() -> float:
    """``SPECTRA_EVAL_FINAL_FT_WARMUP`` (1): warmup epochs of the ``warmcos`` final schedule."""
    return max(0.0, _env_float_or("SPECTRA_EVAL_FINAL_FT_WARMUP", 1.0))


def eval_final_ft_select() -> str:
    """
    ``SPECTRA_EVAL_FINAL_FT_SELECT``: which epoch the final fine-tune keeps. "" (default) = the lowest
    train loss, as every fine-tune does; ``last`` = the schedule's endpoint. A net recovered by a
    crop+flip walk often starts below the train loss that 100 SGD epochs with weight decay end at,
    and the default then keeps epoch 1 (ledger §235).
    """
    name = os.environ.get("SPECTRA_EVAL_FINAL_FT_SELECT", "").strip().lower()
    if name not in ("", "train_loss", "last"):
        raise ValueError(f"SPECTRA_EVAL_FINAL_FT_SELECT={name!r}: expected '', 'train_loss' or 'last'")
    return "last" if name == "last" else ""


def eval_final_ft_batch() -> int:
    """``SPECTRA_EVAL_FINAL_FT_BATCH`` (128): fixed, so the final recipe does not follow the GPU model."""
    return max(2, _env_int_or("SPECTRA_EVAL_FINAL_FT_BATCH", 128))


def eval_final_ft_cuda_graph() -> bool:
    """
    ``SPECTRA_EVAL_FINAL_FT_CUDA_GRAPH=1`` (default off): the final fine-tune replays the network's
    forward and backward as CUDA graphs (``ClassificationHandler.train_model(cuda_graph=True)``). Same
    recipe and arithmetic; at batch 128 a step is ~26 ms of kernel launches, not of compute (ledger §311).
    """
    return _flag("SPECTRA_EVAL_FINAL_FT_CUDA_GRAPH")


def ft_cuda_graph() -> bool:
    """
    ``SPECTRA_FT_CUDA_GRAPH=1`` (default off): an eval walk's per-step full-net fine-tune (recipe A) replays
    the forward and backward as CUDA graphs, one capture per step's architecture. Ignored in ``AGENT_TRAIN``.
    """
    return _flag("SPECTRA_FT_CUDA_GRAPH")


def eval_final_ft_kd() -> bool:
    """``SPECTRA_EVAL_FINAL_FT_KD=1``: the final fine-tune distils from the unpruned original (KD T/α as the walk)."""
    return _flag("SPECTRA_EVAL_FINAL_FT_KD")


def eval_final_ft_origin() -> bool:
    """``SPECTRA_EVAL_FINAL_FT_ORIGIN=1``: also fine-tune the unpruned net with the same recipe — the
    control that separates "the long recipe helps any net" from "it recovers the pruned one"."""
    return _flag("SPECTRA_EVAL_FINAL_FT_ORIGIN")


def eval_final_ft_size_only() -> bool:
    """``SPECTRA_EVAL_FINAL_FT_SIZE_ONLY=1`` (v34, default off): the final fine-tune recovers only the
    size-point candidates (labels from ``SPECTRA_EVAL_SIZE_POINTS``); ``val_best`` and every other walk
    label are dropped with a line. ``origin`` under ``SPECTRA_EVAL_FINAL_FT_ORIGIN`` is still added."""
    return _flag("SPECTRA_EVAL_FINAL_FT_SIZE_ONLY")


def eval_save_widths() -> bool:
    """``SPECTRA_EVAL_SAVE_WIDTHS=1`` (queue row SAMENET, default off): before the final fine-tune, the widths of
    every size-point candidate are written under ``<run_dir>/alloc_widths/`` as JSON ``{module name: out channels}``
    tables (``alloc_walk.save_widths``): ``…__plan.json`` holds the widths the alloc walk aimed at, the table that
    ``SPECTRA_ALLOC_KIND=widths`` and ``SPECTRA_ALLOC_TILT_BASE`` read to make the same cut again; ``…__cut.json`` the
    pruned net's own; ``…__meta.json`` the groups, the landed ratios and the digests. The candidates and the fine-tune
    are untouched, and the global RNG is put back after the save."""
    return _flag("SPECTRA_EVAL_SAVE_WIDTHS")


def eval_save_traj_models() -> bool:
    """``SPECTRA_EVAL_SAVE_TRAJ_MODELS=1``: save the final-FT candidates (before and after the final
    fine-tune) under ``<run_dir>/traj_models/`` as ``state_dict`` + arch/recipe JSON
    (:mod:`src.traj_models`), so a later recipe needs no new walk."""
    return _flag("SPECTRA_EVAL_SAVE_TRAJ_MODELS")


def eval_final_ft_scratch() -> str:
    """
    ``SPECTRA_EVAL_FINAL_FT_SCRATCH`` (default off): also train each final-FT candidate's architecture
    from a fresh init (``1`` = inherit and scratch, ``only`` = scratch alone) — Liu et al. (ICLR 2019)
    "scratch-E", the network-level reading of "throw away the pruned layer and train a new one".
    Budget :func:`eval_final_ft_scratch_epochs` at lr :func:`eval_final_ft_scratch_lr`; the ``origin``
    candidate trained the same way is the recipe's own ceiling.
    """
    raw = os.environ.get("SPECTRA_EVAL_FINAL_FT_SCRATCH", "").strip().lower()
    if raw == "only":
        return "only"
    return "both" if raw in ("1", "true", "yes", "on", "both") else ""


def eval_final_ft_scratch_epochs() -> int:
    return max(1, _env_int_or("SPECTRA_EVAL_FINAL_FT_SCRATCH_EPOCHS", 200))


def eval_final_ft_scratch_lr() -> float:
    return max(1e-6, _env_float_or("SPECTRA_EVAL_FINAL_FT_SCRATCH_LR", 0.1))


def eval_final_ft_scratch_budget() -> str:
    """
    ``SPECTRA_EVAL_FINAL_FT_SCRATCH_BUDGET`` (default ``""`` = off): ``flops`` trains each scratch candidate for
    ``round(E / flop)`` epochs, E = :func:`eval_final_ft_scratch_epochs` and ``flop`` the candidate's kept-FLOPs
    ratio (the origin's is 1.0) -- Liu et al. (ICLR 2019) "Scratch-B": the compute of training the large model for
    the Scratch-E epochs. Anything else raises ValueError. See :func:`scratch_epochs_for`.
    """
    raw = os.environ.get("SPECTRA_EVAL_FINAL_FT_SCRATCH_BUDGET", "").strip().lower()
    if raw in ("", "flops"):
        return raw
    raise ValueError(f"SPECTRA_EVAL_FINAL_FT_SCRATCH_BUDGET={raw!r}: expected '' or 'flops'")


def eval_final_ft_scratch_max_epochs() -> int:
    """``SPECTRA_EVAL_FINAL_FT_SCRATCH_MAX_EPOCHS`` (default 0 = no cap): ceiling on the Scratch-B epochs."""
    return max(0, _env_int_or("SPECTRA_EVAL_FINAL_FT_SCRATCH_MAX_EPOCHS", 0))


def scratch_epochs_for(flop_ratio: float) -> int:
    """
    Epochs of one scratch run. Budget unset: :func:`eval_final_ft_scratch_epochs` whatever ``flop_ratio`` is.
    ``flops``: ``max(1, round(E / max(flop_ratio, 1e-6)))``, then at most
    :func:`eval_final_ft_scratch_max_epochs` when that is above 0.
    """
    base = eval_final_ft_scratch_epochs()
    if not eval_final_ft_scratch_budget():
        return base
    epochs = max(1, int(round(base / max(float(flop_ratio), 1e-6))))
    cap = eval_final_ft_scratch_max_epochs()
    return min(epochs, cap) if cap > 0 else epochs


def cut_rank() -> str:
    """
    ``SPECTRA_CUT_RANK`` (default unset = off): the filter ranking every cut of the eval allocation walk
    (``SPECTRA_EVAL_POLICY=alloc``) takes as its explicit ``ranking`` -- ``random`` is the control that keeps the
    walk's widths and picks the surviving channels at random. Any name :func:`src.pruning.strict_importance_mode`
    does not accept raises ValueError. It is applied only at the eval walk's ``env.step``
    (``alloc_walk.cut_ranking``); the sensitivity probes, the plan agent and the training environment pass their
    own rankings and never read it. ``measured`` and ``redundancy`` stay refused here, as every unknown name is:
    nothing on this path binds their scores (``SPECTRA_CUT_IMPORTANCE`` does).
    """
    raw = os.environ.get("SPECTRA_CUT_RANK", "").strip()
    mode = pruning.strict_importance_mode(raw) if raw else ""
    if mode in ("measured", "redundancy"):
        raise ValueError(f"SPECTRA_CUT_RANK={raw!r}: {mode} needs scores bound from calibration batches, which this "
                         f"flag never binds; set SPECTRA_CUT_IMPORTANCE={mode} instead")
    return mode


def cut_importance() -> Optional[str]:
    """
    ``SPECTRA_CUT_IMPORTANCE`` (default unset = off; queue row FILT): the channel ranking every cut made while an
    evaluation cuts a network takes in place of L1 -- ``l2``, ``fpgm``, ``bn_scale``, ``random`` (``svd`` also works;
    ``l1`` is the unset behaviour, named), and the data criteria ``taylor``, ``measured`` and
    ``redundancy`` (``pruning.DATA_MODES``). Returns None when unset or empty, else the canonical mode of
    :func:`src.pruning.strict_importance_mode` (an unknown name raises ValueError). With None every call site is
    exactly as before: same arguments, same outputs, no log line. Applied at ``alloc_walk.cut_to`` (the plan's
    one-shot cuts and the probes that use it), ``alloc_walk._group_magnitudes`` (the magnitude kinds' scores) and
    ``NetworkEnv.step`` (the walk's cut, over the action's own ranking). It wins over ``SPECTRA_CUT_RANK``. The
    sensitivity probes in ``group_sensitivity``, the plan agent's ``MaskedCut`` and the dry-run size previews keep
    their own rankings.

    The data criteria score channels on calibration TRAIN batches, never on val or test: ``taylor`` by the first-order
    Taylor score over :func:`cut_calib_batches` batches, ``measured`` by the loss rise when the channel alone is
    removed from its group, over :func:`cut_measured_batches` batches (one forward per channel and batch),
    ``redundancy`` by the order in which greedy backward elimination removes the channels of a group on the Gram matrix of
    their values at the input of the convolution that reads them, over :func:`cut_redund_batches` batches (one forward
    per group and batch).
    ``NetworkEnv.step`` scores the model it is about to cut on its own train loader. ``alloc_walk.cut_to`` scores the
    model it copies once, keeps the scores by module name and needs the batches bound
    (``alloc_walk.bind_cut_calibration``, which ``alloc_walk._state`` calls where it draws the plan's calibration
    batches); with none bound a cut is refused (ValueError), never ranked by L1 instead.
    """
    raw = os.environ.get("SPECTRA_CUT_IMPORTANCE", "").strip().lower()
    if not raw:
        return None
    return pruning.strict_importance_mode(raw)


def _cut_batches(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return int(default)
    try:
        count = int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r}: expected an integer of at least 1") from None
    if count < 1:
        raise ValueError(f"{name}={raw!r}: expected an integer of at least 1")
    return count


def cut_calib_batches() -> int:
    """``SPECTRA_CUT_CALIB_BATCHES`` (4, ``group_sensitivity.CALIB_BATCHES``): the calibration train batches that
    ``SPECTRA_CUT_IMPORTANCE=taylor`` accumulates its scores over, one forward and backward each. Read only under that
    mode. ``alloc_walk.cut_to`` takes the first that many of the batches bound to it and refuses a count above them."""
    return _cut_batches("SPECTRA_CUT_CALIB_BATCHES", 4)


def cut_measured_batches() -> int:
    """``SPECTRA_CUT_MEASURED_BATCHES`` (2): the calibration train batches ``SPECTRA_CUT_IMPORTANCE=measured`` reads
    each channel's loss rise on. The cost is one forward per channel and batch, so it has its own key, apart from
    :func:`cut_calib_batches`. Read only under that mode."""
    return _cut_batches("SPECTRA_CUT_MEASURED_BATCHES", 2)


def cut_redund_batches() -> int:
    """``SPECTRA_CUT_REDUND_BATCHES`` (2): the calibration train batches ``SPECTRA_CUT_IMPORTANCE=redundancy`` reads
    each group's channels on (at most 4096 rows of each batch). Its own key, apart from :func:`cut_calib_batches` and
    :func:`cut_measured_batches`. Read only under that mode."""
    return _cut_batches("SPECTRA_CUT_REDUND_BATCHES", 2)


def cut_data_batches(mode: str):
    """``(count, key)``: the batch count of the data criterion ``mode`` and the name of the key that sets it
    (:func:`cut_calib_batches` for ``taylor``, :func:`cut_redund_batches` for ``redundancy``, else
    :func:`cut_measured_batches`)."""
    if mode == "taylor":
        return cut_calib_batches(), "SPECTRA_CUT_CALIB_BATCHES"
    if mode == "redundancy":
        return cut_redund_batches(), "SPECTRA_CUT_REDUND_BATCHES"
    return cut_measured_batches(), "SPECTRA_CUT_MEASURED_BATCHES"


_CUT_IMPORTANCE_ANNOUNCED = None


def announce_cut_importance(log=print) -> Optional[str]:
    """
    ``cut_importance()``, and the first time a mode is in force in this process one line to ``log``:
    ``[eval] cut importance: <mode> (SPECTRA_CUT_IMPORTANCE)``, followed under a data criterion by its batch count,
    ``, <n> calibration train batches (SPECTRA_CUT_CALIB_BATCHES)`` for ``taylor`` and
    ``(SPECTRA_CUT_MEASURED_BATCHES)`` for ``measured``, ``(SPECTRA_CUT_REDUND_BATCHES)`` for ``redundancy``. Nothing is logged when the flag is unset. Called by
    ``alloc_walk._state`` (before the plan's first cut) and ``NetworkEnv.step`` (before the walk's cut).
    """
    global _CUT_IMPORTANCE_ANNOUNCED
    mode = cut_importance()
    if mode is not None and mode != _CUT_IMPORTANCE_ANNOUNCED:
        counts = {"taylor": (cut_calib_batches, "SPECTRA_CUT_CALIB_BATCHES"),
                  "measured": (cut_measured_batches, "SPECTRA_CUT_MEASURED_BATCHES"),
                  "redundancy": (cut_redund_batches, "SPECTRA_CUT_REDUND_BATCHES")}.get(mode)
        tail = f", {counts[0]()} calibration train batches ({counts[1]})" if counts else ""
        _CUT_IMPORTANCE_ANNOUNCED = mode
        log(f"[eval] cut importance: {mode} (SPECTRA_CUT_IMPORTANCE){tail}")
    return mode


def eval_throughput() -> bool:
    """``SPECTRA_EVAL_THROUGHPUT=1`` (default off): measure each final-FT candidate's GPU inference throughput
    (:func:`measure_throughput`) before any fine-tune."""
    return _flag("SPECTRA_EVAL_THROUGHPUT")


def eval_ft_deterministic() -> bool:
    """
    ``SPECTRA_EVAL_FT_DETERMINISTIC=1`` (default off): run the evaluation's fine-tunes with deterministic GPU
    algorithms (:func:`apply_ft_determinism`), so two runs of one cell (same seed, same cut) give the same TEST
    accuracy. Unrelated to ``SPECTRA_EVAL_DETERMINISTIC`` (:func:`eval_deterministic`), which only makes the walk
    policy take its argmax.
    """
    return _flag("SPECTRA_EVAL_FT_DETERMINISTIC")


_FT_DETERMINISM_APPLIED = False


def apply_ft_determinism(log=print) -> bool:
    """
    ``SPECTRA_EVAL_FT_DETERMINISTIC=1`` (default off): switch on deterministic GPU algorithms for the whole process.
    Returns False and touches nothing when the flag is off. When on: ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` unless
    already set (an existing value is kept), ``torch.use_deterministic_algorithms(True, warn_only=True)`` (ops
    with no deterministic CUDA kernel still run and PyTorch names them in a warning), ``cudnn.deterministic=True``
    and ``cudnn.benchmark=False``; one ``[eval] deterministic GPU algorithms ON`` line is logged, and a warning
    if CUDA was already initialised (cuBLAS reads its workspace config at its first use, so determinism may
    not hold). Call it before the first CUDA use. Idempotent: a second call changes and logs nothing and
    returns True.
    """
    global _FT_DETERMINISM_APPLIED
    if not eval_ft_deterministic():
        return False
    if _FT_DETERMINISM_APPLIED:
        return True
    if not os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_initialized():
        log("[eval] WARNING: CUDA was initialised before SPECTRA_EVAL_FT_DETERMINISTIC was applied; "
            "cuBLAS determinism may not hold")
    log("[eval] deterministic GPU algorithms ON: cudnn.deterministic=1 benchmark=0 "
        f"CUBLAS_WORKSPACE_CONFIG={os.environ['CUBLAS_WORKSPACE_CONFIG']} (warn_only)")
    _FT_DETERMINISM_APPLIED = True
    return True


def eval_throughput_batches() -> Tuple[int, ...]:
    """``SPECTRA_EVAL_THROUGHPUT_BATCHES`` (default ``256,1``): the batch sizes :func:`measure_throughput` times."""
    out = []
    for part in (os.environ.get("SPECTRA_EVAL_THROUGHPUT_BATCHES", "").strip() or "256,1").split(","):
        try:
            value = int(part)
        except ValueError:
            continue
        if value > 0 and value not in out:
            out.append(value)
    return tuple(out) or (256, 1)


def measure_throughput(model, input_shape, device, batches=(256, 1), warmup_iters=None, timed_iters=None,
                       repeats=3) -> dict:
    """
    ``{batch: {"img_s": float, "ms": float}}``: fp32 inference speed of a deepcopy of ``model`` (eval mode,
    ``torch.no_grad``) on zero-filled synthetic inputs ``torch.zeros(batch, *input_shape)`` -- no RNG is drawn and
    ``model`` is never touched. Per batch size: ``warmup_iters`` forwards, then ``repeats`` timed runs of
    ``timed_iters`` forwards each (CUDA: ``torch.cuda.synchronize()`` before and after each run); ``img_s`` and
    ``ms`` (per forward) are medians over the repeats. ``warmup_iters`` / ``timed_iters`` default to 20 / 50 for
    batches above 1 and 50 / 300 for batch 1. On CUDA ``torch.backends.cudnn.benchmark`` is True while measuring
    and restored afterwards; ``cudnn.deterministic`` is left as it is. With ``SPECTRA_EVAL_FT_DETERMINISTIC=1``
    (:func:`eval_ft_deterministic`) ``benchmark`` is left untouched, so the timer cannot switch on a
    non-deterministic algorithm selection.
    """
    import copy
    import statistics
    import time
    device = torch.device(device)
    work = copy.deepcopy(model).to(device).eval()
    cuda = device.type == "cuda"
    prev_benchmark = torch.backends.cudnn.benchmark
    results = {}
    try:
        if cuda and not eval_ft_deterministic():
            torch.backends.cudnn.benchmark = True
        with torch.no_grad():
            for batch in batches:
                batch = int(batch)
                warm = int(warmup_iters) if warmup_iters is not None else (50 if batch == 1 else 20)
                timed = int(timed_iters) if timed_iters is not None else (300 if batch == 1 else 50)
                x = torch.zeros(batch, *tuple(int(d) for d in input_shape), device=device)
                for _ in range(warm):
                    work(x)
                img_s, ms = [], []
                for _ in range(max(1, int(repeats))):
                    if cuda:
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    for _ in range(timed):
                        work(x)
                    if cuda:
                        torch.cuda.synchronize()
                    elapsed = max(time.perf_counter() - start, 1e-9)
                    img_s.append(batch * timed / elapsed)
                    ms.append(1000.0 * elapsed / timed)
                results[batch] = {"img_s": float(statistics.median(img_s)), "ms": float(statistics.median(ms))}
    finally:
        torch.backends.cudnn.benchmark = prev_benchmark
        del work
    return results


def eval_final_ft_from() -> str:
    """
    ``SPECTRA_EVAL_FINAL_FT_FROM=<traj_models dir>`` (TRAJ TEST; default off): skip the walk and run the
    final fine-tune on the candidates an earlier job saved there (``SPECTRA_EVAL_SAVE_TRAJ_MODELS=1``),
    so a new final recipe (scratch, KD, epochs) costs no new walk.
    """
    return os.environ.get("SPECTRA_EVAL_FINAL_FT_FROM", "").strip()


def eval_save_final() -> str:
    """
    ``SPECTRA_EVAL_SAVE_FINAL=<dir>`` (TRAJ TEST; default off): after a pruned candidate's final fine-tune,
    save the recovered model there as ``<net>__seed<S>__final.pt`` + ``.json`` (:func:`src.traj_models.final_stem`):
    the ``state_dict``, the arch and a meta with the origin's path and totals, the landed ratios, the final-FT
    epochs, the seed, the alloc kind and target, and the val / TEST accuracies as the eval logged them. Stage 1
    of a two-stage plan (D10); a stage-2 eval reads it through ``SPECTRA_EVAL_ORIGIN_FROM``. The origin control
    (``SPECTRA_EVAL_FINAL_FT_ORIGIN``) and scratch copies are never saved.
    """
    return os.environ.get("SPECTRA_EVAL_SAVE_FINAL", "").strip()


def eval_origin_from() -> str:
    """
    ``SPECTRA_EVAL_ORIGIN_FROM=<stem>`` (default off): the eval's network is the recovered pruned model a stage-1
    job saved under ``SPECTRA_EVAL_SAVE_FINAL`` (``<stem>.pt`` + ``<stem>.json``), rebuilt strictly into the
    config's template before anything reads it (origin accuracy, sensitivities, tokens, totals, the walk, the
    origin control). Every ratio the job prints is then relative to that model; the stage-1 meta carries the
    original origin's totals. One network per job, and the meta's origin path must equal the config's.
    """
    return os.environ.get("SPECTRA_EVAL_ORIGIN_FROM", "").strip()


def eval_proxy_fidelity() -> Tuple[float, ...]:
    """
    ``SPECTRA_EVAL_PROXY_FIDELITY=0.9,0.7`` (TRAJ TEST; default off): the first time the walk's kept
    params reach each fraction, :mod:`src.proxy_fidelity` scores a fixed candidate set cut from that
    state under every in-loop proxy and the final fine-tune. The walk itself is unchanged.
    """
    out = []
    for part in os.environ.get("SPECTRA_EVAL_PROXY_FIDELITY", "").split(","):
        try:
            value = float(part)
        except ValueError:
            continue
        if 0.0 < value < 1.0:
            out.append(value)
    return tuple(sorted(set(out), reverse=True))


def eval_proxy_budgets() -> Tuple[Tuple[int, int], ...]:
    """``SPECTRA_EVAL_PROXY_BUDGETS`` (default ``12x4,40x10``: the agent's training budget and the TEST
    walk's): recipe-A fine-tune proxies as epoch cap x patience."""
    out = []
    raw = os.environ.get("SPECTRA_EVAL_PROXY_BUDGETS", "").strip() or "12x4,40x10"
    for part in raw.split(","):
        epochs, _, patience = part.strip().lower().partition("x")
        try:
            out.append((max(1, int(epochs)), max(1, int(patience or epochs))))
        except ValueError:
            continue
    return tuple(out)


def eval_proxy_final_seeds() -> Tuple[int, ...]:
    """``SPECTRA_EVAL_PROXY_FINAL_SEEDS`` (default ``0,1``): one final fine-tune per seed; the second
    is the noise ceiling the proxies are read against."""
    out = []
    for part in (os.environ.get("SPECTRA_EVAL_PROXY_FINAL_SEEDS", "").strip() or "0,1").split(","):
        try:
            out.append(int(part))
        except ValueError:
            continue
    return tuple(dict.fromkeys(out))


def eval_proxy_final_epochs() -> int:
    """``SPECTRA_EVAL_PROXY_FINAL_EPOCHS`` (100): the battery's final fine-tune, separate from
    ``SPECTRA_EVAL_FINAL_FT_EPOCHS`` so a battery walk emits no TRAJ ``final_ft`` rows."""
    return max(1, _env_int_or("SPECTRA_EVAL_PROXY_FINAL_EPOCHS", 100))


def eval_proxy_where_rows() -> int:
    """``SPECTRA_EVAL_PROXY_WHERE_ROWS`` (4): other groups cut at the same share of the network."""
    return max(0, _env_int_or("SPECTRA_EVAL_PROXY_WHERE_ROWS", 4))


def ft_group_first_epochs() -> int:
    """
    ``SPECTRA_FT_GROUP_FIRST_EPOCHS=<n>`` (recipe A only; default 0 = off): after a structural
    cut, train only the rewritten group (producers, consumer slices, norms; everything else
    frozen, frozen BatchNorms held in eval) for up to ``n`` epochs, then run recipe A's
    full-net fine-tune unchanged. FT kill-table hypothesis (ii); the budget is additive.
    """
    return max(0, _env_int_or("SPECTRA_FT_GROUP_FIRST_EPOCHS", 0))


def ft_group_first_patience(default: int = 2) -> int:
    return max(1, _env_int_or("SPECTRA_FT_GROUP_FIRST_PATIENCE", default))


def ft_reinit_then_polish() -> bool:
    """``SPECTRA_FT_REINIT_THEN_POLISH=1`` — C-G followed by a short full-net polish (C-G+)."""
    return _flag("SPECTRA_FT_REINIT_THEN_POLISH")


def ft_recipe(train_compressed_layer_only: bool = False) -> str:
    """Name of the fine-tune recipe in force; polish implies reinit.

    C-PCA and A-LSQ are closed-form weight edits followed by recipe A's full-net
    fine-tune. They do not take the C-G "train only the new group" path.
    """
    if ft_reinit_then_polish():
        return "C-G+"
    if ft_pca_reinit():
        return "C-PCA"
    if ft_reinit_edited():
        return "C-G"
    if ft_lsq_consumers():
        return "A-LSQ"
    return "B" if train_compressed_layer_only else "A"


def _env_int_or(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        return int(raw) if raw else int(default)
    except ValueError:
        return int(default)


def _env_float_or(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        return float(raw) if raw else float(default)
    except ValueError:
        return float(default)


def ft_reinit_epochs(default: int = 60) -> int:
    """
    Epoch cap for training the reinitialised group (``SPECTRA_FT_REINIT_EPOCHS``, default 60).
    NEON's "until convergence" was num_epoch=100 with patience 10 on the train loss; a CNN
    group trained from scratch needs more than the 12-epoch policy-training budget, so this
    cap is separate from ``SPECTRA_TRAIN_FT_EPOCHS`` and ``--num_epochs``. Stops early on
    ``ft_reinit_patience`` epochs without a val improvement.
    """
    return _env_int_or("SPECTRA_FT_REINIT_EPOCHS", default)


def ft_reinit_patience(default: int = 6) -> int:
    """Val-plateau patience for the reinitialised group (``SPECTRA_FT_REINIT_PATIENCE``, default 6)."""
    return _env_int_or("SPECTRA_FT_REINIT_PATIENCE", default)


def ft_reinit_scope() -> str:
    """
    Which tensors of the edited group are re-drawn (``SPECTRA_FT_REINIT_SCOPE``):

    * ``group`` (default, NEON-source-literal): producers **and** consumer input slices and the
      group norms — upstream rebuilt ``Linear(in, new)``, ``Linear(new, out)`` and the BN.
    * ``producers`` (Gilad's oral wording, "the remaining filters of the newly-pruned layer"):
      producers and the group norms only; consumers keep their surviving input slices and
      adapt by training. On a residual stream this re-draws one stage's conv2s, not its conv1s.

    Both keep the same trainable set (the whole edited group). Part of the policy contract.
    """
    raw = os.environ.get("SPECTRA_FT_REINIT_SCOPE", "group").strip().lower()
    return "producers" if raw in ("producers", "producer", "owners") else "group"


def ft_reinit_select() -> str:
    """
    Model selection inside the group training: ``val`` (default; the reward is post-FT val
    Δacc, and the paper flow says train the new layer *until convergence*) or ``train``
    (NEON upstream: best train loss, patience on the train loss).
    """
    raw = os.environ.get("SPECTRA_FT_REINIT_SELECT", "val").strip().lower()
    return "train" if raw == "train" else "val"


def ft_polish_epochs(default: int = 8) -> int:
    """Epoch cap for the C-G+ full-net polish (``SPECTRA_FT_POLISH_EPOCHS``, default 8)."""
    return _env_int_or("SPECTRA_FT_POLISH_EPOCHS", default)


def ft_polish_patience(default: int = 3) -> int:
    """Val patience for the polish (``SPECTRA_FT_POLISH_PATIENCE``, default 3)."""
    return _env_int_or("SPECTRA_FT_POLISH_PATIENCE", default)


def ft_polish_lr_mult(default: float = 0.1) -> float:
    """Polish learning-rate multiplier on the FT lr (``SPECTRA_FT_POLISH_LR_MULT``, default 0.1)."""
    return _env_float_or("SPECTRA_FT_POLISH_LR_MULT", default)


def eval_counterfactual() -> bool:
    """
    ``SPECTRA_EVAL_COUNTERFACTUAL=1`` (V6, default off) — at every actor step of an eval walk,
    also ask the frozen actor what it would do on three *counterfactual* states built from the
    real one (layer features zeroed; layer features shuffled across positions; everything but
    the positional/type/marker channels zeroed) and log whether the argmax changes. One extra
    forward per variant, no extra FT. Fraction of steps whose action depends on the content is
    the cheapest identification of "does the policy read the state at all" — the question that
    must be answered before any encoder GPU (ledger §16 was measured under a uniform policy).
    """
    return _flag("SPECTRA_EVAL_COUNTERFACTUAL")


def time_decide() -> bool:
    """
    ``SPECTRA_TIME_DECIDE=1`` (default off) — record each eval-walk decision as a ``step.decide``
    stage: the frozen actor's forward and pick, or the heuristic's pick, so actor and heuristic
    walks are timed the same way. Counterfactual probes stay outside it. ``scripts/cost_readout.py``
    reports the mean per decision; it replaces the between-steps upper bound
    (EFFICIENCY_AND_TRANSFER §3.4, §11 item 3).
    """
    return _flag("SPECTRA_TIME_DECIDE")


def refresh_all_features() -> bool:
    """
    ``SPECTRA_REFRESH_ALL_FEATURES=1`` — NEON "feature-maps update": after a structural edit,
    re-extract the activation moments of *every* layer before the next state (upstream
    rebuilt the FeatureExtractor each step). Default off keeps the live behaviour (only the
    edited row's span is refreshed; downstream moments stay cached from before the edit).
    The P8 profiles turn it on; it is part of the policy contract.
    """
    return _flag("SPECTRA_REFRESH_ALL_FEATURES")


def mask_policy(dist, legal: torch.Tensor):
    """Apply the legal-rate mask to a plain Categorical or to the rate head of a factored one."""
    if is_factored_dist(dist):
        return dist.with_rate(apply_action_mask(dist.rate, legal))
    return apply_action_mask(dist, legal)


def pick_action(dist, legal: torch.Tensor, *, deterministic: bool, device):
    """
    ``(rate_idx: int, rank_idx: int | None, logp: float)`` from a masked policy.
    Ranking index is None for a plain Categorical (the caller maps rate index → ranking via
    ``action_rankings_dict``) and for identity under a factored head.
    """
    masked = mask_policy(dist, legal)
    if is_factored_dist(masked):
        if deterministic:
            r, k = masked.argmax()
        else:
            r, k = masked.sample()
        r_i, k_i = int(r.item()), int(k.item())
        logp = float(masked.log_prob(r_i, k_i).item())
        if r_i == masked.identity_index:
            return r_i, None, logp
        return r_i, k_i, logp
    if deterministic:
        probs = masked.probs
        while probs.dim() > 1:
            probs = probs[0]
        r = probs.argmax().reshape(1)
    else:
        r = masked.sample().reshape(1)
    return int(r.item()), None, float(masked.log_prob(r.to(masked.probs.device)).reshape(-1)[0].item())


# ---------------------------------------------------------------- v3 (16 Sep): keep-learning governor

def probe_every() -> int:
    """Deterministic fixed-probe evaluation every N on-policy episodes (0 = off)."""
    return max(0, int(os.environ.get("SPECTRA_PROBE_EVERY", "0") or 0))


def probe_net_patterns():
    """Substrings of catalog paths that form the probe set (``SPECTRA_PROBE_NETS``, comma list)."""
    raw = os.environ.get("SPECTRA_PROBE_NETS", "").strip()
    return [p.strip() for p in raw.split(",") if p.strip()]


def probe_score_kind() -> str:
    """
    What the fixed probe measures (``SPECTRA_PROBE_SCORE``):

    * ``cut`` (default, v3–V6): mean ``1 − kept`` at the deepest in-band point of the argmax
      walk. Saturates at the deepest *legal* walk — on thin probe nets that is the mild clone —
      and is blind to Δacc, so a kinder policy at equal depth cannot score higher. Every 12/4
      arm froze at the same 0.262 for this reason (V7 diagnosis, 21 Sep).
    * ``area``: mean slack-weighted in-band cut area (``NetworkEnv.episode_inband_area``):
      Σ_in-band steps (size removed) × (remaining slack / τ). Deeper-in-band and
      kinder-at-equal-depth both raise it; an over-budget walk earns nothing past the band.
    * ``target`` (v10, ``SPECTRA_FIXED_TARGET``): mean fixed-target return (val Δacc in pp at
      the target, minus any miss penalty) of argmax walks at each ``target_probe_keeps`` target.
      Accuracy at equal size, which is what ``cut`` and ``area`` could not see.
    """
    raw = os.environ.get("SPECTRA_PROBE_SCORE", "cut").strip().lower()
    return raw if raw in ("area", "target") else "cut"


def state_tokens() -> str:
    """
    What a state token is (``SPECTRA_STATE_TOKENS``, V8 representation cell):

    * ``layers`` (default, every actor so far): one token per layer; channel coupling enters
      only as a learned same-group attention scalar.
    * ``groups``: one token per prune unit (coupling id) = mean of its member layer tokens +
      four structure columns, with a learned feeds / fed-by relation bias
      (``src/group_tokens.py``). Changes the token width → pinned in ``policy_config``.
    """
    raw = os.environ.get("SPECTRA_STATE_TOKENS", "layers").strip().lower()
    return "groups" if raw == "groups" else "layers"


def min_episodes(default: int) -> int:
    """Never stop on patience before this many episodes (``SPECTRA_MIN_EPISODES``)."""
    raw = os.environ.get("SPECTRA_MIN_EPISODES", "").strip()
    return int(raw) if raw else int(default)


def patience_episodes(default: int) -> int:
    """Episodes without a selection-score improvement before stopping (``SPECTRA_PATIENCE_EPISODES``)."""
    raw = os.environ.get("SPECTRA_PATIENCE_EPISODES", "").strip()
    return int(raw) if raw else int(default)


def rewind_best() -> bool:
    """
    ``SPECTRA_REWIND_BEST=1`` (Ido 15 Sep): when the **probe** score has not improved for
    ``SPECTRA_REWIND_PATIENCE`` episodes, reload the best snapshot's actor+critic, reset Adam,
    bump the entropy coefficient for ``SPECTRA_REWIND_ENTROPY_EPISODES`` episodes and continue
    (PBT "exploit" / Go-Explore "return, then explore"). Never on the raw 4-net batch max.
    """
    return _flag("SPECTRA_REWIND_BEST")


def rewind_patience() -> int:
    return max(1, int(os.environ.get("SPECTRA_REWIND_PATIENCE", "50")))


def rewind_max() -> int:
    return max(0, int(os.environ.get("SPECTRA_REWIND_MAX", "3")))


def rewind_entropy() -> float:
    return float(os.environ.get("SPECTRA_REWIND_ENTROPY", "0.02"))


def rewind_entropy_episodes() -> int:
    return max(1, int(os.environ.get("SPECTRA_REWIND_ENTROPY_EPISODES", "30")))


class LearningGovernor:
    """
    Decides *when a train stops*, *what counts as improvement* and *when to rewind*.

    v2 stopped when the 4-episode ``batch_score`` had not beaten its historical max for
    ``max(n_nets, 100)`` episodes. That max is a biased order statistic of a noisy,
    composition-dependent score (audit H3): B died at episode 116 with a still-mixed
    policy, A at 256 while its train-best never moved TEST. Here the score that is
    patience'd is the caller's *selection score* (a deterministic fixed probe when
    ``SPECTRA_PROBE_EVERY`` is on), there is a minimum on-policy lifetime, and an optional
    probe-gated rewind to the elite weights. Pure bookkeeping — no torch — so it is unit
    testable; the trainer performs the actual reload.
    """

    def __init__(self, *, min_episodes: int, patience: int, rewind: bool,
                 rewind_patience: int, rewind_max: int, best_score: float = float("-inf"),
                 since_improvement: int = 0):
        self.min_episodes = int(min_episodes)
        self.patience = int(patience)
        self.rewind = bool(rewind)
        self.rewind_patience = int(rewind_patience)
        self.rewind_max = int(rewind_max)
        self.best_score = float(best_score)
        self.since_improvement = int(since_improvement)
        self.since_rewind_or_improvement = 0
        self.rewinds = 0
        self.has_elite = best_score > float("-inf")

    def observe(self, score, episodes_added: int) -> dict:
        """
        Register a selection score after ``episodes_added`` new on-policy episodes.
        ``score`` may be None (no new probe this round): only the counters advance.
        Returns ``{"new_best", "rewind", "since"}``.
        """
        new_best = False
        if score is not None and float(score) > self.best_score:
            self.best_score = float(score)
            self.since_improvement = 0
            self.since_rewind_or_improvement = 0
            self.has_elite = True
            new_best = True
        else:
            self.since_improvement += int(episodes_added)
            self.since_rewind_or_improvement += int(episodes_added)
        do_rewind = (self.rewind and self.has_elite and not new_best
                     and self.rewinds < self.rewind_max
                     and self.since_rewind_or_improvement >= self.rewind_patience)
        if do_rewind:
            self.rewinds += 1
            self.since_rewind_or_improvement = 0
        return {"new_best": new_best, "rewind": do_rewind, "since": self.since_improvement}

    def should_stop(self, episode_idx: int) -> bool:
        return int(episode_idx) >= self.min_episodes and self.since_improvement >= self.patience


INBUDGET_OVER_PENALTY = 1_000_000.0


def inbudget_checkpointing() -> bool:
    """
    Save ``latest_best_*`` on in-budget compression, not max discounted return.

    Default on for ``structural_unified`` / ``structural_prefer``. Cube-root / NEON training left
    ``latest_best`` on the identity policy because a 0-return never-prune beat
    every legal cut's large negative return (ledger Chain B 20945576).
    Override with ``SPECTRA_CHECKPOINT=return`` to restore discounted-return
    selection, or ``=inbudget_compression`` to force it on any mode.
    """
    raw = os.environ.get("SPECTRA_CHECKPOINT", "").strip().lower()
    if raw in ("return", "discounted", "neon", "0", "false", "off"):
        return False
    if raw in ("inbudget", "inbudget_compression", "1", "true", "yes", "on"):
        return True
    mode = os.environ.get("SPECTRA_REWARD_MODE", "neon").strip().lower()
    if mode in ("structural_unified", "structural_prefer"):
        return True
    # Cubes otherwise select identity as latest_best (20945576): 0-return never-prune
    # beats every legal cut's large negative return.
    if actor_skip_overbudget() and mode in (
            "neon", "structural", "structural_guard", "structural_band"):
        return True
    return False


def checkpoint_criterion() -> str:
    """
    ``return`` (discounted return), ``inbudget`` (F1 ρ-sum with a −1e6 over-budget penalty)
    or ``val_best`` (``1 − kept`` at the deepest in-band point of the episode — the
    training-side twin of the TRAJ ``val_best`` TEST point, bounded in [0, 1) and comparable
    across nets; ``SPECTRA_CHECKPOINT=val_best``). PPO batches average this per-episode
    score; the F1 penalty would let one over-budget episode sink a whole batch.
    """
    raw = os.environ.get("SPECTRA_CHECKPOINT", "").strip().lower()
    if raw in ("val_best", "valbest", "inband_kept"):
        return "val_best"
    return "inbudget" if inbudget_checkpointing() else "return"


def inbudget_checkpoint_score(rho_sum: float, overshoot_sum: float, any_over: bool) -> float:
    """Higher is better. Any over-budget episode loses to every in-budget one."""
    if any_over:
        return -INBUDGET_OVER_PENALTY - float(overshoot_sum)
    return float(rho_sum)


def stem_rows() -> int:
    """How many leading prunable rows are treated as stem (identity-only under fortify)."""
    return max(0, int(os.environ.get("SPECTRA_STEM_ROWS", "1")))


def min_width_for_prune() -> int:
    """Layers at or below this alive width may only take the identity action under fortify."""
    return max(1, int(os.environ.get("SPECTRA_MIN_WIDTH_FOR_PRUNE", "2")))


def plan_min_width() -> int:
    """
    ``SPECTRA_PLAN_MIN_WIDTH`` (default off = 1): the narrowest width the plan decoders may plan for any group
    (``plan_agent.decode`` / ``scale_decode``, ``alloc_walk.plan_targets``), so that a plan never asks the eval walk
    for a width its legal mask refuses (``alive_count <= min_width_for_prune()`` is identity-only). ``walk`` reads
    ``min_width_for_prune()`` itself (2 unless ``SPECTRA_MIN_WIDTH_FOR_PRUNE`` says otherwise); an integer below 2
    leaves every decoder as it was. v17 (ledger §350–§351): T0-F planned six width-1 groups on r56-w4, the walk
    floored them at 2, declared the plan complete 5 % of the FLOPs above its budget and its stall fallback cut a
    residual stream to the chance floor.
    """
    raw = os.environ.get("SPECTRA_PLAN_MIN_WIDTH", "").strip().lower()
    if not raw:
        return 1
    if raw == "walk":
        return max(1, min_width_for_prune())
    try:
        return max(1, int(raw))
    except ValueError:
        raise ValueError(f"SPECTRA_PLAN_MIN_WIDTH={raw!r}: expected an integer or walk") from None


PLAN_RESIDUAL_MODES = ("off", "sens", "sens_cost", "auto")


def plan_residual(default: Optional[str] = "off") -> Optional[str]:
    """
    ``SPECTRA_PLAN_RESIDUAL`` (default off): the plan agent as a residual on a no-agent rule (T2, v18). ``sens`` /
    ``sens_cost`` name the prior rule (``alloc_walk.weights``), ``auto`` takes sens_cost on a params instance and sens
    on a FLOPs one (the best rule at each budget, ledger §357–§359), per instance so it holds under
    ``SPECTRA_PLAN_BUDGET=mixed``. The plan is then ``plan_agent.residual_decode``: keep_g ∝ w_g · exp(z_g) with the
    rule's weights w and the agent's scores z, so the zero-init agent starts at the rule's plan exactly. ``default``
    is returned when the flag is unset (None lets ``plan_for_env`` tell unset from off); off is as before.
    """
    raw = os.environ.get("SPECTRA_PLAN_RESIDUAL", "").strip().lower()
    if not raw:
        return default
    if raw not in PLAN_RESIDUAL_MODES:
        raise ValueError(f"SPECTRA_PLAN_RESIDUAL={raw!r}: expected one of {PLAN_RESIDUAL_MODES}")
    return raw


def plan_residual_alpha(default: Optional[float] = 0.5) -> Optional[float]:
    """``SPECTRA_PLAN_RESIDUAL_ALPHA`` (0.5): the prior rule's sensitivity power, the rules' own ``a``
    (``SPECTRA_ALLOC_ALPHA`` at eval, so the prior is the comparator's plan). ``default`` when unset."""
    raw = os.environ.get("SPECTRA_PLAN_RESIDUAL_ALPHA", "").strip()
    return float(raw) if raw else default


def plan_residual_sigma() -> float:
    """
    ``SPECTRA_PLAN_RESIDUAL_SIGMA`` (0.25): the trainer's starting σ under the residual, scaling its SIGMA →
    SIGMA_FLOOR schedule by RESIDUAL_SIGMA / SIGMA (0.25 → 0.1 by default). ``decode`` moves a keep by
    σ · keep · (1 − keep) per unit of z (0.12 at keep 0.6 under σ = 0.5); ``residual_decode`` moves it by about
    σ · keep, so 0.25 explores the same ±0.12–0.15 of keep at the κ the trainer draws, before the rescale to the budget.
    """
    return max(0.0, _env_float_or("SPECTRA_PLAN_RESIDUAL_SIGMA", 0.25))


def plan_residual_zmax(default: Optional[float] = 0.0) -> Optional[float]:
    """
    ``SPECTRA_PLAN_RESIDUAL_ZMAX`` (default 0 = off): a trust region on the T2 residual (v20). With zmax > 0
    ``plan_agent.residual_decode`` exponentiates z_eff = zmax · tanh(z / zmax) in place of z, so no group's weight
    leaves a factor e^±zmax of the prior rule's; the agent still samples and scores the raw z. Ledger §361: unbounded,
    T2-F's frozen residual moved 10–22 of r56-w4's 30 groups by up to 0.62 of keep and lost 1.89 pp to its prior.
    ``default`` is returned when the flag is unset (None lets ``plan_for_env`` tell unset from 0); a negative, infinite
    or non-numeric value is refused.
    """
    raw = os.environ.get("SPECTRA_PLAN_RESIDUAL_ZMAX", "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"SPECTRA_PLAN_RESIDUAL_ZMAX={raw!r}: expected a number >= 0") from None
    if not 0.0 <= value < float("inf"):  # refuses nan too
        raise ValueError(f"SPECTRA_PLAN_RESIDUAL_ZMAX={raw!r}: expected a finite number >= 0")
    return value


def alloc_grid_round() -> bool:
    """
    ``SPECTRA_ALLOC_GRID_ROUND=1`` (v18, default off): the alloc walk rounds a decoded plan onto its rate grid before it
    walks (``alloc_walk._state`` / ``grid_round_widths``). Each group goes to the nearest width the walk's ``choose``
    chains reach exactly from the origin under the eval's legal mask (stem rows, ``min_width_for_prune``, the passes and
    group-once), then single groups step along that grid until the plan keeps at most the walk's own target and no more
    than 0.01 less, so the walk lands on its target with no stall and no strongest-cut fallback. Off, a uniform plan
    on VGG-19 C100 at params 0.6 decoded x0.581, every non-stem group stopped after one 0.8 cut and the walk stalled
    at x0.642.
    """
    return _flag("SPECTRA_ALLOC_GRID_ROUND")


def plan_structural_only() -> bool:
    """
    ``SPECTRA_PLAN_STRUCTURAL_ONLY`` (default off): the plans (``group_sensitivity.group_plan`` and through it
    ``ParamModel`` / ``FlopModel`` rows, ``MaskedCut``, ``plan_for_env``, ``alloc_walk.plan_targets``) leave out every
    group whose cut the walk does not realize as a structural edit (``group_sensitivity.realizes_structurally``), so
    those groups stay whole and a plan's predicted size is the size the cut reaches. v18: on ShuffleNetV2 the stage
    streams pass through chunk / cat / channel shuffle and their cuts fall back to masking, which shrinks nothing, so the
    agent's walks ended above the size target and uniform's below it. Off: every plan is as in tree_v17.
    """
    return _flag("SPECTRA_PLAN_STRUCTURAL_ONLY")


# ---------------------------------------------------------------- AGENT-V2 (26 Nov 2026): the plan trainer's upgrades
#
# ``docs/paper/AGENT_AUDIT_26NOV.md`` (findings F1-F16, the fixes table of its section 2); queue row AGENT-V2. Every
# flag below is new and default off, and each is read by ``plan_trainer.run`` (or ``plan_agent``) only: with all of
# them unset the trainer's draws, plans, updates, records, log lines and checkpoints are tree_v41's, to the bit
# (``tests/test_agent_v2.py``). A flag that is on is named in the trainer's opening line (after ``| av2:``) and written
# to every checkpoint, so a chained job under other flags is refused (``plan_trainer.check_resume``).
#
#   rank  flag                                   what it changes
#   1b    SPECTRA_PLAN_PROXY=cutce | bnce<N>     the reward is the change in val cross-entropy (plan_agent.parse_proxy)
#   2     SPECTRA_PLAN_ADV=rank|global|floor:s   how the K rewards of an instance become advantages
#   3     SPECTRA_PLAN_MIRROR=1                  K / 2 draws and their mirror images
#   4     SPECTRA_PLAN_MENU_BOUND=B              the menu logits are B tanh(psi / B)
#         SPECTRA_PLAN_MENU_ENT=beta             an annealed entropy bonus on the mean shares
#         SPECTRA_PLAN_MENU_KAPPA=bins|film      the menu head reads the budget through a per-bin embedding
#         SPECTRA_PLAN_MENU_LOG=1                psi, its range and the per-plan shares in every record
#         SPECTRA_PLAN_MENU_SHARE_FLOOR=p|auto   the mean plan's share floor (auto under the bound)
#         SPECTRA_PLAN_MENU_SIGMA_ANNEAL=1       sigma_u follows the scores' sigma schedule
#   5     SPECTRA_PLAN_SPLIT=1                   half the plans draw the scores, half the menu logits; two advantages
#   6     SPECTRA_PLAN_EMA=d                     an averaged copy of the weights, saved beside the last iterate
#         SPECTRA_PLAN_LR_SCHEDULE=cosine        the lr falls to 0 over the run
#   8     SPECTRA_PLAN_GNORM=sqrt|linear         the scores' log-density over sqrt(G) (or G)
#   9     SPECTRA_PLAN_KAPPA_POINTS=k1,k2[:p[:w]] part of the budgets are drawn near the registered points
#   12    SPECTRA_PLAN_SAMPLE=family[:t]         networks drawn by family
#   14    SPECTRA_PLAN_FS_GUARD=x                a diverged fs<S> fine-tune is flagged; its plan takes the median
#   16    SPECTRA_PLAN_CHECK=1|refuse            three plans per network cut for real against the masked cut
#   17    SPECTRA_PLAN_CONTRACT=1|warn           the state contract in the checkpoint, refused on a mismatch


def _plan_number(name: str, default: float, low: float, high: float, low_open: bool = False):
    """A float flag within [low, high) ((low, high) when ``low_open``); ``default`` when unset. Refuses anything else
    (nan and inf too) with the flag's name."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return float(default)
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r}: expected a number") from None
    if not (low <= value < high) or (low_open and value == low):
        bounds = f"{'above' if low_open else 'at least'} {low:g}" + ("" if high == float("inf") else f" and below {high:g}")
        raise ValueError(f"{name}={raw!r}: expected a finite number {bounds}")
    return value


def plan_adv() -> Tuple[str, Optional[float]]:
    """
    ``SPECTRA_PLAN_ADV`` (default off = ``("off", None)``: r - mean, over the K-plan SD + 1e-6 under NORM_ADV, as
    before). Audit F4 / F7: the per-instance SD has no floor, so an instance whose plans differ by one val image, or
    all sit at chance, is scaled up to a full-size gradient.

    * ``rank``: centred ranks of the K rewards (``plan_agent.rank_utilities``; ES fitness shaping, Salimans et al.
      2017): invariant to any increasing map of the rewards, ties share a rank (a flat instance gives no gradient).
    * ``global`` / ``global:<decay>``: r - mean over a running mean of the per-instance SD (decay 0.99), one scale for
      every instance, so an instance weighs by its own spread.
    * ``floor:<s0>``: r - mean over max(SD, s0), s0 in reward units (points).

    Any of the three replaces the NORM_ADV division.
    """
    raw = os.environ.get("SPECTRA_PLAN_ADV", "").strip().lower()
    if not raw or raw in ("off", "0"):
        return "off", None
    name, _sep, arg = raw.partition(":")
    try:
        if name == "rank" and not arg:
            return "rank", None
        if name == "global":
            decay = float(arg) if arg else 0.99
            if 0.0 < decay < 1.0:
                return "global", decay
        if name == "floor" and arg:
            s0 = float(arg)
            if 0.0 < s0 < float("inf"):
                return "floor", s0
    except ValueError:
        pass
    raise ValueError(f"SPECTRA_PLAN_ADV={raw!r}: expected rank, global, global:<decay in (0, 1)> or floor:<s0 above 0>")


def plan_mirror() -> bool:
    """``SPECTRA_PLAN_MIRROR=1`` (default off): mirrored sampling (audit F7). The trainer draws K / 2 noise vectors and
    plays each with both signs (the scores' and, under the menu, the logits'), so the K plans are K / 2 pairs
    mu +- sigma eps: a pair cancels the even-order part of the reward around mu at no extra reward read. K must be
    even."""
    return _flag("SPECTRA_PLAN_MIRROR")


def plan_menu_bound() -> float:
    """``SPECTRA_PLAN_MENU_BOUND`` (default 0 = off): B, the bound on the menu's mean logits, psi = B tanh(raw / B)
    (audit F2: unbounded, a logit gap of about 10 is never flipped by sigma_u = 2 and exploration stops). Stored in the
    checkpoint (``menu_bound``) and applied by the frozen policy too. The bounded init, B tanh(MENU_INIT / B), leaves
    the other rules more than the default share floor, so the mean plan's floor follows it (``plan_menu_share_floor``)."""
    return _plan_number("SPECTRA_PLAN_MENU_BOUND", 0.0, 0.0, float("inf"))


def plan_menu_entropy() -> float:
    """``SPECTRA_PLAN_MENU_ENT`` (default 0 = off): beta, the weight of an entropy bonus on the mean shares,
    loss -= beta_t H(softmax psi), with beta_t falling linearly from beta to 0 over the scores' sigma decay span
    (SIGMA_DECAY of the instances), so the last part of the run trains without it."""
    return _plan_number("SPECTRA_PLAN_MENU_ENT", 0.0, 0.0, float("inf"))


PLAN_MENU_KAPPA_KINDS = ("bins", "film")


def plan_menu_kappa() -> Optional[Tuple[str, int]]:
    """
    ``SPECTRA_PLAN_MENU_KAPPA`` (default off = None): how the menu head reads the budget (audit F2: kappa is one of 260
    inputs, and under Adam one input moves a logit a few hundred times slower than the 256 encoder outputs do).
    ``bins`` / ``bins:<n>`` adds a learned 256-wide embedding of kappa's bin (n equal bins over the trainer's kappa
    range, 5 by default; a kappa outside the range takes the nearest bin) to the pooled token output; ``film`` /
    ``film:<n>`` also scales the pooled output by 1 + a second, zero-started embedding. Returns ``(kind, n)``.
    """
    raw = os.environ.get("SPECTRA_PLAN_MENU_KAPPA", "").strip().lower()
    if not raw or raw in ("off", "0"):
        return None
    name, sep, arg = raw.partition(":")
    if name in PLAN_MENU_KAPPA_KINDS and ((not sep) or (arg.isdigit() and int(arg) >= 2)):
        return name, int(arg) if arg else 5
    raise ValueError(f"SPECTRA_PLAN_MENU_KAPPA={raw!r}: expected bins, film, bins:<n> or film:<n> with n >= 2")


def plan_menu_log() -> bool:
    """``SPECTRA_PLAN_MENU_LOG=1`` (default off): every instance's record also carries the mean logits (``menu_psi``),
    their range max - min (``menu_psi_range``) and each sampled plan's shares (``menu_shares``); only the mean share
    is logged otherwise."""
    return _flag("SPECTRA_PLAN_MENU_LOG")


def plan_menu_share_floor():
    """``SPECTRA_PLAN_MENU_SHARE_FLOOR`` (unset = None: ``plan_agent.MENU_SHARE_FLOOR``, or ``auto`` under
    ``SPECTRA_PLAN_MENU_BOUND``): the share under which the mean plan drops a rule. ``auto`` is the smallest floor that
    keeps the untrained agent's mean plan on the anchor's plan (``plan_agent.menu_floor``). Returns None, ``"auto"`` or
    a float in (0, 0.5)."""
    raw = os.environ.get("SPECTRA_PLAN_MENU_SHARE_FLOOR", "").strip().lower()
    if not raw:
        return None
    if raw == "auto":
        return "auto"
    return _plan_number("SPECTRA_PLAN_MENU_SHARE_FLOOR", 0.0, 0.0, 0.5, low_open=True)


def plan_menu_sigma_anneal() -> bool:
    """``SPECTRA_PLAN_MENU_SIGMA_ANNEAL=1`` (default off): the menu logits' sigma_u follows the scores' sigma schedule
    (MENU_SIGMA times sigma(it) / sigma(0)) instead of staying constant."""
    return _flag("SPECTRA_PLAN_MENU_SIGMA_ANNEAL")


def plan_split() -> bool:
    """``SPECTRA_PLAN_SPLIT=1`` (default off; menu only): split credit (audit F3). The first K / 2 plans of an instance
    draw the scores and play the mean plan's shares; the other K / 2 play the mean scores and draw the menu logits.
    Each half has its own advantages and scores only its own part's log-density, so the per-group correction is
    trained at the blend the frozen agent plays and is not multiplied by the rule switches' reward swings."""
    return _flag("SPECTRA_PLAN_SPLIT")


def plan_ema() -> float:
    """``SPECTRA_PLAN_EMA`` (default 0 = off): d, the decay of an exponential moving average of the policy's weights
    (audit F6; Polyak averaging), updated after every optimizer step with decay min(d, (1 + t) / (10 + t)). The
    averaged policy is saved beside the last iterate as ``policy_ema_latest.pt`` at every save and as
    ``policy_ema_it<N>.pt`` at the end; both are fixed before any read."""
    return _plan_number("SPECTRA_PLAN_EMA", 0.0, 0.0, 1.0)


def plan_lr_schedule() -> str:
    """``SPECTRA_PLAN_LR_SCHEDULE`` (default ``constant``): ``cosine`` decays the lr to 0 over the run's updates,
    lr_t = LR (1 + cos(pi t / T)) / 2 (audit F6)."""
    raw = os.environ.get("SPECTRA_PLAN_LR_SCHEDULE", "").strip().lower() or "constant"
    if raw not in ("constant", "cosine"):
        raise ValueError(f"SPECTRA_PLAN_LR_SCHEDULE={raw!r}: expected constant or cosine")
    return raw


def plan_gnorm() -> str:
    """``SPECTRA_PLAN_GNORM`` (default off): ``sqrt`` divides the scores' log-density of an instance by sqrt(G), G its
    group count, ``linear`` by G (audit F9: the score's noise grows as sqrt(G), so the networks with many groups set
    the direction of each update). The menu logits' term, K wide on every network, is left as it is."""
    raw = os.environ.get("SPECTRA_PLAN_GNORM", "").strip().lower()
    if not raw or raw in ("off", "0"):
        return "off"
    if raw not in ("sqrt", "linear"):
        raise ValueError(f"SPECTRA_PLAN_GNORM={raw!r}: expected sqrt or linear")
    return raw


def plan_kappa_points():
    """
    ``SPECTRA_PLAN_KAPPA_POINTS`` (default off = None): ``k1,k2,...[:p[:w]]``, a mixture for the trainer's budget
    draw (audit F5: an evaluation point outside the training range). With probability p (0.5) kappa is uniform within
    +-w (0.05) of one of the listed points, else uniform over SPECTRA_PLAN_KAPPA as before. The uniform range itself
    is SPECTRA_PLAN_KAPPA, which needs no new flag. Returns ``(points, p, w)``.
    """
    raw = os.environ.get("SPECTRA_PLAN_KAPPA_POINTS", "").strip()
    if not raw:
        return None
    parts = raw.split(":")
    try:
        points = tuple(float(v) for v in parts[0].split(",") if v.strip())
        prob = float(parts[1]) if len(parts) > 1 and parts[1].strip() else 0.5
        width = float(parts[2]) if len(parts) > 2 and parts[2].strip() else 0.05
    except ValueError:
        points, prob, width = (), -1.0, -1.0
    if not points or len(parts) > 3 or not all(0.0 < v < 1.0 for v in points) or not 0.0 < prob <= 1.0 \
            or not 0.0 <= width < 0.5:
        raise ValueError(f"SPECTRA_PLAN_KAPPA_POINTS={raw!r}: expected k1,k2,...[:p[:w]] with each k in (0, 1), "
                         "p in (0, 1] and w in [0, 0.5)")
    return points, prob, width


def plan_sample() -> Tuple[str, float]:
    """
    ``SPECTRA_PLAN_SAMPLE`` (default ``net`` = ``("net", 0.0)``: every catalog network equally likely, as before).
    ``family`` / ``family:<t>`` draws a network with probability proportional to (its family's size)^-t (audit F13):
    t = 1 (the default) is a uniform draw over families, then over the family's networks; t = 0 is the network draw.
    Families are ``plan_family`` of the checkpoint names.
    """
    raw = os.environ.get("SPECTRA_PLAN_SAMPLE", "").strip().lower()
    if not raw or raw == "net":
        return "net", 0.0
    name, _sep, arg = raw.partition(":")
    try:
        t = float(arg) if arg else 1.0
    except ValueError:
        t = -1.0
    if name != "family" or not 0.0 <= t <= 1.0:
        raise ValueError(f"SPECTRA_PLAN_SAMPLE={raw!r}: expected net, family or family:<t in [0, 1]>")
    return "family", t


def plan_room() -> Optional[Tuple[str, float, float]]:
    """
    ``SPECTRA_PLAN_ROOM`` (default unset, empty or ``off`` = None: the trainer's instance draw as before):
    ``<signal>[:<T>[:<mix>]]`` -> ``(signal, T, mix)``. Instances (catalog networks) are then drawn in proportion to the
    learning signal they offer, as Prioritized Level Replay does (Jiang et al., ICML 2021): every instance once first,
    then rank-based priorities on a per-instance score mixed with a staleness term. ``signal`` is ``spread`` (the mean
    positive advantage of the draw's K plans) or ``rule`` (the room of its best plan above the rule the agent starts
    from, which needs the residual). ``T`` (the rank priorities' temperature, in (0, 10]; default 0.3) and ``mix`` (the
    staleness term's share, in [0, 1]; default 0.3). Refused (ValueError): an unknown signal, a T or mix out of range or
    not a number, an empty field, and more than three fields.
    """
    raw = os.environ.get("SPECTRA_PLAN_ROOM", "").strip().lower()
    if not raw or raw == "off":
        return None
    parts = raw.split(":")
    signal = parts[0].strip()
    try:
        t = float(parts[1]) if len(parts) > 1 else 0.3
        mix = float(parts[2]) if len(parts) > 2 else 0.3
    except ValueError:
        t, mix = -1.0, -1.0
    if len(parts) > 3 or signal not in ("spread", "rule") or not 0.0 < t <= 10.0 or not 0.0 <= mix <= 1.0:
        raise ValueError(f"SPECTRA_PLAN_ROOM={raw!r}: expected spread or rule, then optionally :<T in (0, 10]> and "
                         ":<mix in [0, 1]> (spread, rule, rule:0.3, rule:0.5:0.2)")
    return signal, t, mix


def plan_family(name: str) -> str:
    """The architecture family of a catalog checkpoint, from its file name ``<arch>_<dataset>_<source>_...``: the
    thin ResNets by depth (``resnet20-width10`` -> ``thin-resnet20``), a width multiplier dropped
    (``mobilenet-v2x0.5`` -> ``mobilenet-v2``), else the architecture without its trailing digits (``resnet56`` ->
    ``resnet``, ``wrn-28-2`` -> ``wrn``, ``vgg11`` -> ``vgg``, ``repvgga0`` -> ``repvgga``)."""
    import re
    arch = os.path.basename(str(name)).split("_")[0].lower()
    if "-width" in arch:
        return "thin-" + arch.split("-width")[0]
    cut = re.sub(r"x[0-9.]+$", "", arch)
    if cut != arch:
        return cut
    return re.sub(r"[-0-9.]+$", "", arch) or arch


def plan_fs_guard() -> float:
    """``SPECTRA_PLAN_FS_GUARD`` (default 0 = off): the ``fs<S>`` proxy's divergence guard (audit F11). At 1 a
    fine-tune whose loss or weights go non-finite is flagged; above 1 so is a step whose loss exceeds that many times
    the first step's. The fine-tune stops there, and the trainer gives the flagged plan the median reward of its
    instance's other plans and counts it (``diverged`` in the record)."""
    value = _plan_number("SPECTRA_PLAN_FS_GUARD", 0.0, 0.0, float("inf"))
    if 0.0 < value < 1.0:
        raise ValueError(f"SPECTRA_PLAN_FS_GUARD={value:g}: expected 0 (off), 1 (non-finite only) or a loss ratio above 1")
    return value


def plan_check() -> str:
    """``SPECTRA_PLAN_CHECK`` (default off): the masked-vs-real gate (audit F14). ``1`` / ``warn`` checks three plans
    per catalog network at the start (the even cut and the prior's or sens plan at 0.6, and one deep sampled plan at
    kappa 0.35), each cut for real against the analytic size and the masked cut's accuracy, prints the dead filters
    per group and closes with one ``[plan] check gate: PASS | FAIL`` line; ``refuse`` also stops the run on a FAIL.
    The job's generators are put back after the extra cuts, so the run that follows is the run without the flag."""
    raw = os.environ.get("SPECTRA_PLAN_CHECK", "").strip().lower()
    if not raw or raw in ("0", "off"):
        return "off"
    if raw in ("1", "warn", "on"):
        return "warn"
    if raw == "refuse":
        return "refuse"
    raise ValueError(f"SPECTRA_PLAN_CHECK={raw!r}: expected 1, warn or refuse")


def plan_contract() -> str:
    """``SPECTRA_PLAN_CONTRACT`` (default off): the state contract (audit F15). ``1`` makes the trainer write the
    contract its states were built under into every checkpoint (``state_contract``: the token layout and
    ``plan_state_contract``). A frozen agent whose checkpoint carries one is refused on a job whose contract differs
    (``plan_agent.check_contract``), whatever this flag says, unless it is ``warn``, which prints the differences
    instead."""
    raw = os.environ.get("SPECTRA_PLAN_CONTRACT", "").strip().lower()
    if not raw or raw in ("0", "off"):
        return "off"
    if raw in ("1", "on"):
        return "on"
    if raw == "warn":
        return "warn"
    raise ValueError(f"SPECTRA_PLAN_CONTRACT={raw!r}: expected 1 or warn")


def plan_state_contract() -> dict:
    """The settings, as this job reads them, that shape the state the plan agent is given and the cut its reward
    scores: the channels of a token (``state_dump.layout`` follows the first six), the stem and narrow-width marks,
    which row the reset marks, the activation probe, the sensitivity measurement and the cut's filter ranking. The walk
    actor's ``policy_config.json`` pins most of them whenever ``SPECTRA_ACTOR_CHECKPOINT_PATH`` is set; a job without
    that actor, or under another one, reads other values."""
    import src.group_sensitivity as group_sensitivity
    return {
        "fortify": int(fortify_enabled()), "budget_in_state": int(budget_in_state()),
        "state_slack": int(state_slack()), "state_groupcost": int(state_groupcost()),
        "fixed_target": int(fixed_target()), "state_sens": int(state_sens()), "state_tokens": state_tokens(),
        "state_align": "next" if state_align_next() else "prev", "stem_rows": int(stem_rows()),
        "min_width_for_prune": int(min_width_for_prune()), "refresh_all_features": int(refresh_all_features()),
        "probe_batches": max(1, _env_int_or("SPECTRA_PROBE_BATCHES", 2)),
        "sens_bn_recal": int(group_sensitivity.sens_bn_recal()), "structural_only": int(plan_structural_only()),
        "filter_importance": os.environ.get("SPECTRA_FILTER_IMPORTANCE", "").strip().lower() or "default",
    }


# ---------------------------------------------------------------- C2-RT (28 Nov 2026): the recovery-aligned reward
#
# Queue row C2-RT; ledger §461 (TRACE) measured the object. Every flag below is new and default off: with all of them
# unset the trainer's draws, plans, updates, records, log lines and checkpoints, and the frozen agent's plan, are those
# of tree_v42 with HEAD's trainer, to the bit (``tests/test_c2_probe_reward.py``).
#
#   SPECTRA_PLAN_PROXY=pr<S>              the reward is the val read after the first S SGD steps of the gentle 2-epoch
#                                         recovery on the real cut (plan_agent.NetInstance.probe_reward); the plan
#                                         trainer's grammar only (plan_agent.parse_proxy(..., pr=True))
#   SPECTRA_PLAN_PR_LR=lr                 the constant lr of those steps (0.01); with S it is named after ``| av2:`` in
#                                         the trainer's opening line and written to every checkpoint (``pr_steps``,
#                                         ``pr_lr``), so a chained job under another proxy, S or lr is refused
#   SPECTRA_PLAN_PR_GRAPH=1               those steps replay the forward and backward as CUDA graphs (speed only)
#   SPECTRA_PLAN_AGENT_WEIGHTS=ema|last   an evaluation refuses a plan-agent checkpoint that holds the other weights
#
# ``SPECTRA_SENS_BN_RECAL`` needs nothing new for the trainer: every measurement it makes goes through
# ``group_sensitivity.group_sensitivity``, which reads the flag (the states' sensitivity columns through
# ``NetworkEnv._group_sensitivity_features`` -> ``layer_features``; the residual's prior and the menu's sens and
# sens_cost rules through ``NetInstance.from_env``; the menu's sens_thresh rule through ``alloc_walk.curve_probes``),
# and ``plan_state_contract`` above already records its value.


def plan_pr_lr() -> float:
    """``SPECTRA_PLAN_PR_LR`` (0.01): the learning rate of the ``pr<S>`` reward's S SGD steps
    (``plan_agent.NetInstance.probe_reward``), constant over them: the peak of the 2-epoch recovery whose cosine steps
    once per epoch, so every step of its first epoch runs at it (ledger §461). A finite number above 0."""
    return _plan_number("SPECTRA_PLAN_PR_LR", 0.01, 0.0, float("inf"), low_open=True)


def plan_pr_graph() -> bool:
    """``SPECTRA_PLAN_PR_GRAPH=1`` (default off): the ``pr<S>`` reward's steps replay each plan's forward and backward
    as CUDA graphs (``ClassificationHandler.train_model(cuda_graph=True)``, as the final recovery does under
    ``SPECTRA_EVAL_FINAL_FT_CUDA_GRAPH``): the same recipe and arithmetic, one capture per plan. Speed only, so it is
    named in the trainer's opening line and not written to the checkpoints (a chained job may change it). Eager, with
    the handler's own line, wherever ``cuda_graph_blocker`` says a graph cannot apply (no CUDA device among them)."""
    return _flag("SPECTRA_PLAN_PR_GRAPH")


PLAN_AGENT_WEIGHTS = ("ema", "last")


def plan_agent_weights() -> Optional[str]:
    """``SPECTRA_PLAN_AGENT_WEIGHTS`` (default unset = None: nothing is checked, as before): ``ema`` | ``last``, the
    weights an evaluation expects in the checkpoint ``SPECTRA_PLAN_AGENT`` names. ``ema`` = the averaged weights a
    trainer under ``SPECTRA_PLAN_EMA`` saves beside its last iterate (``policy_ema_latest.pt`` / ``policy_ema_it<N>.pt``,
    ``weights="ema"`` in the blob); ``last`` = a last iterate. ``plan_agent.plan_for_env`` refuses the other kind
    before anything is measured and prints one line naming the weights it loaded. The flag picks no file: the
    checkpoint is still the one ``SPECTRA_PLAN_AGENT`` names."""
    raw = os.environ.get("SPECTRA_PLAN_AGENT_WEIGHTS", "").strip().lower()
    if not raw:
        return None
    if raw not in PLAN_AGENT_WEIGHTS:
        raise ValueError(f"SPECTRA_PLAN_AGENT_WEIGHTS={raw!r}: expected one of {PLAN_AGENT_WEIGHTS}")
    return raw


def entropy_anneal_horizon() -> int:
    return max(1, int(os.environ.get("SPECTRA_ENTROPY_ANNEAL_HORIZON", "100")))


def entropy_min_coef(base: float) -> float:
    raw = os.environ.get("SPECTRA_ENTROPY_MIN", "").strip()
    if raw:
        return float(raw)
    return 0.2 * base


def entropy_coef(episode_idx: int, warmup_len: int, base: float) -> float:
    """Constant base during warmup; linear decay toward entropy_min after warmup when fortify on."""
    if not fortify_enabled() or episode_idx < warmup_len:
        return base
    t = min((episode_idx - warmup_len) / float(entropy_anneal_horizon()), 1.0)
    lo = entropy_min_coef(base)
    return base + (lo - base) * t


STATE_SLACK_DIM = 2  # accuracy slack, pass progress


def fortify_token_dim() -> int:
    n = FORTIFY_TOKEN_DIM if fortify_enabled() else 0
    if budget_in_state():
        n += 1
    if state_slack():
        n += STATE_SLACK_DIM
    if state_groupcost():
        n += STATE_GROUPCOST_DIM
    if fixed_target():
        n += STATE_TARGET_DIM
    if state_sens():
        n += STATE_SENS_DIM
    return n


def build_fortify_features(
    num_layers: int,
    coupling_ids: torch.Tensor,
    topology: Sequence,
    device,
    dtype=torch.float32,
) -> torch.Tensor:
    """
    Representation fortification channels (already ~[0,1], not z-scored with raw moments):

      0 relative_depth in [0,1]
      1 is_stem (first SPECTRA_STEM_ROWS layers)
      2 is_coupled (shares coupling id with another layer — skip / group signal)
      3 width_norm = out_channels_or_features / max_width (from topology cols)
    """
    if num_layers == 0:
        return torch.zeros(0, FORTIFY_TOKEN_DIM, device=device, dtype=dtype)

    depths = torch.arange(num_layers, device=device, dtype=dtype) / max(num_layers - 1, 1)
    stem = torch.zeros(num_layers, device=device, dtype=dtype)
    stem[: min(stem_rows(), num_layers)] = 1.0

    coupled = torch.zeros(num_layers, device=device, dtype=dtype)
    if coupling_ids is not None and coupling_ids.numel() == num_layers:
        for cid in torch.unique(coupling_ids):
            idx = (coupling_ids == cid).nonzero(as_tuple=False).flatten()
            if idx.numel() > 1:
                coupled[idx] = 1.0

    widths = []
    for i in range(num_layers):
        row = topology[i] if i < len(topology) and topology[i] else [0.0] * 7
        kind = int(row[0]) if row else 0
        if kind == 2:  # Conv
            w = float(row[2]) if len(row) > 2 else 0.0
        elif kind == 1:  # Linear
            w = float(row[6]) if len(row) > 6 else 0.0
        else:
            w = float(row[2]) if len(row) > 2 else 0.0
        widths.append(max(w, 0.0))
    width_t = torch.tensor(widths, device=device, dtype=dtype)
    width_norm = width_t / width_t.max().clamp_min(1.0)

    return torch.stack([depths, stem, coupled, width_norm], dim=1)


def group_once_per_pass() -> bool:
    """
    A coupled channel group may be structurally cut at most once per pass (default off).

    The row walk visits every Conv/Linear once per pass, but a residual stream is *owned*
    by many rows: in a CIFAR ResNet stage every block's ``conv2`` (plus the shortcut conv)
    produces the same channel dimension, so a stage of 9 blocks exposes its stream to 9–10
    rate decisions per pass while each block-internal ``conv1`` is exposed once. Because
    ``target_width`` is applied to the *alive* width, repeated visits compound:
    Path 3 argmax on r56-w4 (job 20945568) took 0.9 on six consecutive owning rows and
    walked the stage-2 stream 8→7→6→5→4→3→2 (75 % of that stream) while the conv1s lost one
    channel each; that is the −25 pp cliff at 0.667 params.

    When this is on, ``NetworkEnv`` remembers the layer indices of every group it has
    structurally pruned in the current pass and ``legal_action_mask`` forces identity on
    later rows whose main layer belongs to such a group. Rate semantics are unchanged: a
    0.8 on a stream is one 20 % cut of that stream per pass. Frozen Path 3 replays (flag
    unset) are untouched. Pin with ``SPECTRA_GROUP_ONCE_PER_PASS=1``.
    """
    raw = os.environ.get("SPECTRA_GROUP_ONCE_PER_PASS", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def snapshot_baseline():
    """
    ``SPECTRA_SNAPSHOT_BASELINE=<float>``: when a new ``latest_best`` beats this score,
    the trainer freezes a copy under ``runs/<job>/snapshots/`` and drops a
    ``SNAPSHOT_READY.json`` marker so an ops watcher can fork ``eval_c10_thin_traj``
    without stopping the train. Unset (default) disables the hook. ``latest_best`` alone
    is not a scientific checkpoint: it is the episode with the best *train* score, which
    for the frozen s42 actor was warm-up episode 34 (a uniform-random walk).
    """
    raw = os.environ.get("SPECTRA_SNAPSHOT_BASELINE", "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def legal_action_mask(
    compression_rates: Dict[int, float],
    *,
    row_index: int,
    alive_count: int,
    device,
    force_identity: bool = False,
    group_param_fraction: Optional[float] = None,
) -> torch.Tensor:
    """
    Bool mask over discrete actions.

    Always on (library hygiene):
      * rates that cannot change width (target_width == alive) → illegal if rate < 1
      * layers already at 1 alive channel → identity only

    When fortify is enabled (default) additionally:
      * stem rows → only rate == 1.0
      * narrow layers (alive <= min_width) → only rate == 1.0

    ``force_identity`` is the caller's own reason to allow identity only (e.g. the row's
    coupled group was already cut this pass under ``SPECTRA_GROUP_ONCE_PER_PASS``).

    Budget menu (``SPECTRA_ACTION_MENU=budget``): legality is decided on the **mapped**
    keep rate (``effective_rates`` with ``group_param_fraction``), STOP is legal on every
    row including stems and locked groups, and a request the group cannot pay for is
    illegal (never rounded to a one-channel cut).
    """
    n = len(compression_rates)
    mask = torch.ones(n, dtype=torch.bool, device=device)

    force_identity = bool(force_identity) or alive_count <= 1
    if fortify_enabled():
        force_identity = force_identity or (row_index < stem_rows()) or (
            alive_count <= min_width_for_prune())

    budget = action_menu() == "budget"
    unknown_fraction = budget and group_param_fraction is None
    mapped = effective_rates(compression_rates,
                             0.0 if group_param_fraction is None else float(group_param_fraction),
                             group_width=None if unknown_fraction else int(alive_count))
    for idx, raw in compression_rates.items():
        keep, is_stop, feasible = mapped[idx]
        # STOP (budget menu, rate < 0) is legal on every row, including stems.
        if is_stop:
            mask[idx] = True
            continue
        if force_identity:
            mask[idx] = abs(float(keep) - 1.0) < 1e-9 and not (budget and 0.0 < float(raw) < 1.0)
            continue
        if unknown_fraction and 0.0 < float(raw) < 1.0:
            # Caller could not price the group: a budget cut stays legal; the env prices it.
            continue
        if not feasible:
            mask[idx] = False
            continue
        if float(keep) >= 1.0:
            continue
        # No-op compressions are pure credit-assignment noise (always illegal).
        if pruning.target_width(alive_count, float(keep)) >= alive_count:
            mask[idx] = False

    if not mask.any():
        for idx, rate in compression_rates.items():
            if abs(float(rate) - 1.0) < 1e-9:
                mask[idx] = True
                break
        if not mask.any():
            mask[0] = True
    return mask


def actor_skip_overbudget() -> bool:
    """
    Keep NEON cubes off the generic encoder when the walk left the τ-band.

    Empty-band nets (C100 residuals, skinny r56-w4) produce only −reduction³
    steps; those gradients teach "never prune" and fold latest_best to identity.
    Critic still sees the violation. Pin with ``SPECTRA_ACTOR_SKIP_OVERBUDGET=1``.
    """
    raw = os.environ.get("SPECTRA_ACTOR_SKIP_OVERBUDGET", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def policy_gradient_advantages(adv: torch.Tensor, step_over, skip_overbudget: bool):
    """
    Advantage tensor for the actor plus a kind flag: ``full``, ``masked``, ``skip``.

    Whole-episode skip is only for walks that were over-budget on *every* step
    (empty band). Mixed walks zero the violating steps so the in-budget prefix
    still teaches the intended arm, and the stop boundary is not a −reduction³
    blast through the shared encoder. Standardise on kept steps only.
    """
    adv = adv.detach()
    n = int(adv.shape[0])
    over = torch.zeros(n, dtype=torch.bool, device=adv.device)
    if skip_overbudget and step_over:
        flags = [bool(x) for x in list(step_over)[:n]]
        if flags:
            over[:len(flags)] = torch.tensor(flags, dtype=torch.bool, device=adv.device)
    over_b = over.view([-1] + [1] * (adv.ndim - 1))
    if skip_overbudget and n > 0 and bool(over.all().item()):
        return adv, "skip"
    if skip_overbudget and n > 0 and bool(over.any().item()):
        kept = adv[~over]
        if kept.numel() > 1:
            mu = kept.mean()
            sd = kept.std(unbiased=False)
            adv = (adv - mu) / (sd + 1e-8)
        adv = torch.where(over_b, torch.zeros_like(adv), adv)
        return adv, "masked"
    if adv.numel() > 1:
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    return adv, "full"


def train_respects_size_floor() -> bool:
    """
    Apply the eval param/FLOP floor during *training* (identity-pad + look-ahead).

    Default off so already-running trains keep the old MDP. Paper TEST identity-pads
    at 0.70 params; without this the actor is trained on post-floor states eval never
    visits. Pin with ``SPECTRA_TRAIN_RESPECT_FLOOR=1``.
    """
    raw = os.environ.get("SPECTRA_TRAIN_RESPECT_FLOOR", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def eval_min_param_ratio() -> float:
    """Stop applying non-identity prune actions in eval once params fall below this fraction."""
    return float(os.environ.get("SPECTRA_EVAL_MIN_PARAM_RATIO", "0.70"))


def eval_trajectory_enabled() -> bool:
    """Unconstrained TEST walk: no identity-pad; quote a curve, not one stop.

    Phase A still uses look-ahead so the walk *labels* a ~0.70 hold. Phase B
    then applies the actor's blocked cut and continues to the end. After every
    real prune+FT the test loader is scored. Selection is on **val** Δacc
    (never on test). Default off so Path 3 identity-pad TESTs stay reproducible.
    Pin ``SPECTRA_EVAL_TRAJECTORY=1``.
    """
    raw = os.environ.get("SPECTRA_EVAL_TRAJECTORY", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def eval_lean_walk() -> bool:
    """``SPECTRA_EVAL_LEAN_WALK=1`` (v34, default off): on the TEST walk, a cut step whose point reaches no
    size target skips the TEST read and the top-5 capture (its point carries ``test_acc`` NaN); the origin
    point and every point that first reaches a size target (``SPECTRA_EVAL_SIZE_MATCH`` /
    ``SPECTRA_EVAL_SIZE_POINTS``) are read in full. No cut depends on these reads."""
    return _flag("SPECTRA_EVAL_LEAN_WALK")


def eval_identity_memo() -> bool:
    """``SPECTRA_EVAL_IDENTITY_MEMO=1`` (E1, default off): in an eval walk (not ``AGENT_TRAIN``), an identity
    step (rate 1) reuses the last val read of the same, unchanged model and prints the same two lines instead
    of reading val again. It applies only while a weakref and a fingerprint of every state_dict tensor
    (data_ptr, shape, dtype, version) and ``.training`` show the same model, with the same loader and the same
    AMP / channels_last. Cleared at reset and rollback. For a non-persistent loader it burns the one seed draw
    a new iterator would have made, so the RNG stream is unchanged. Output identical by construction."""
    return _flag("SPECTRA_EVAL_IDENTITY_MEMO")


def eval_skip_state() -> bool:
    """``SPECTRA_EVAL_SKIP_STATE=1`` (E1, default off): in a non-actor ``EVAL_TEST`` walk, ``NetworkEnv.step``
    skips the per-step next-state encoding (the plan policy never reads it). The runner turns it off whenever
    the filter importance is random, whose generator the encoding advances."""
    return _flag("SPECTRA_EVAL_SKIP_STATE")


def eval_cache_reads() -> bool:
    """``SPECTRA_EVAL_CACHE_READS=1`` (E1, default off): in an ``EVAL_TEST`` walk the runner wraps the val and
    test loaders in ``utils.HostCachedEvalLoader``, which replays the same batches from host memory after the
    first complete pass. Refused (with a logged reason) for a non-persistent loader or one above
    ``SPECTRA_EVAL_CACHE_READS_MB``. The original loaders are restored before the final fine-tune."""
    return _flag("SPECTRA_EVAL_CACHE_READS")


def eval_cache_reads_mb() -> int:
    """``SPECTRA_EVAL_CACHE_READS_MB`` (E1, default 1024): the byte cap, in MB, per split for the cached reads."""
    return max(0, _env_int_or("SPECTRA_EVAL_CACHE_READS_MB", 1024))


def eval_e1_diag() -> bool:
    """``SPECTRA_EVAL_E1_DIAG=1`` (E1, default off, read-only): log ``[e1] diag`` lines with the sha256 of each
    final-FT candidate's state_dict and of the CPU / CUDA RNG states before the recovery, and of the recovered
    state_dict after it. Hashing alters no state and draws no RNG."""
    return _flag("SPECTRA_EVAL_E1_DIAG")


def trajectory_release_floor(at_budget: bool, actor_idx: int, guarded_idx: int) -> bool:
    """True when trajectory Phase A should record the hold and enter Phase B."""
    if at_budget:
        return True
    return int(actor_idx) != int(guarded_idx)


def select_trajectory_points(points, *, min_param: float, tau_pp: float,
                             size_match: Optional[Tuple[str, float]] = None) -> dict:
    """Pick labeled TEST points from a recorded prune curve.

    ``points`` are dicts with ``param``, ``flop``, ``val_dacc_pp``, ``test_dacc_pp``.
    ``val_best`` is the *most compressed* in-budget val point (not the kindest
    Δacc). Test Δacc is reported at that step but never used to pick it.
    ``size_match`` (``(kind, target)`` from :func:`eval_size_match`) adds the first point
    at or below that fraction kept, whatever its Δacc.
    """
    pts = list(points or [])
    origin = pts[0] if pts else None
    terminal = pts[-1] if pts else None
    floor_cross = None
    for p in pts:
        if float(p["param"]) <= float(min_param) + 1e-12:
            floor_cross = p
            break
    above = [p for p in pts if float(p["param"]) + 1e-12 >= float(min_param)]
    floor_hold = None
    if above:
        floor_hold = min(
            above,
            key=lambda p: (float(p["param"]), float(p["flop"]), -float(p["val_dacc_pp"])),
        )
    in_tau = [p for p in pts if float(p["val_dacc_pp"]) + 1e-12 >= -float(tau_pp)]
    val_best = None
    if in_tau:
        val_best = min(
            in_tau,
            key=lambda p: (float(p["param"]), float(p["flop"]), -float(p["val_dacc_pp"])),
        )
    out = {
        "origin": origin,
        "floor_hold": floor_hold,
        "floor_cross": floor_cross,
        "val_best": val_best,
        "terminal": terminal,
    }
    if size_match is not None:
        kind, target = size_match
        out["size_match"] = next(
            (p for p in pts if float(p[kind]) <= float(target) + 1e-12), None)
    return out


def eval_min_flop_ratio() -> float:
    """
    Eval FLOP floor (fraction kept). ``0`` disables (default) so running jobs
    are unchanged. Typical A/B: ``0.70``. Residual 3x3 groups can sit at 70%
    params and ~55% FLOPs; this stops the walk on compute, not just size.
    """
    raw = os.environ.get("SPECTRA_EVAL_MIN_FLOP_RATIO", "0").strip()
    if not raw:
        return 0.0
    return max(0.0, float(raw))


def eval_lookahead_enabled() -> bool:
    """Refuse a prune whose previewed param/FLOP ratio would land below a floor.

    Explicit ``SPECTRA_EVAL_LOOKAHEAD=0`` reproduces the leaky Path 3 TESTs
    (C10-thin r20 printed ``params x0.600`` despite ``MIN_PARAM=0.70``: one
    0.8 group-cut overshoots, then identity-pad). Unset now means *on*
    whenever a param or FLOP floor is live — the FLOP path already did this.

    Trajectory TESTs own Phase-A look-ahead in the runner; this flag stays
    off there so identity-pad cannot also fire.
    """
    if eval_trajectory_enabled():
        return False
    raw = os.environ.get("SPECTRA_EVAL_LOOKAHEAD", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    return eval_min_flop_ratio() > 0 or eval_min_param_ratio() > 0


def eval_prefer_param_per_flop() -> bool:
    """
    Eval overlay: when a FLOP floor is on, prefer cuts with high Δparams/ΔFLOPs
    so parameter count falls before the FLOP budget binds. Default off.
    """
    raw = os.environ.get("SPECTRA_EVAL_PREFER_PARAM_PER_FLOP", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def eval_at_size_floor(env) -> tuple:
    """
    ``(stop, reason)`` for eval identity-pad.

    reason is ``param``, ``flop``, or ``""``. FLOPs are not probed unless the
    FLOP floor is on.
    """
    min_param = eval_min_param_ratio()
    if float(env.param_ratio()) <= min_param:
        return True, "param"
    min_flop = eval_min_flop_ratio()
    if min_flop > 0 and float(env.flops_ratio()) <= min_flop:
        return True, "flop"
    return False, ""


def identity_action_index(compression_rates: Dict[int, float]) -> int:
    return next(
        (i for i, r in compression_rates.items() if abs(float(r) - 1.0) < 1e-9),
        0,
    )


def _rate_respects_eval_floors(env, rate: float, min_param: float, min_flop: float) -> bool:
    if abs(float(rate) - 1.0) < 1e-9:
        return True
    preview_both = getattr(env, "preview_ratios", None)
    if min_flop > 0 and callable(preview_both):
        param_r, flop_r = preview_both(rate)
        if float(param_r) + 1e-9 < min_param:
            return False
        return float(flop_r) + 1e-9 >= min_flop
    if float(env.preview_param_ratio(rate)) + 1e-9 < min_param:
        return False
    if min_flop > 0:
        preview_f = getattr(env, "preview_flops_ratio", None)
        if callable(preview_f) and float(preview_f(rate)) + 1e-9 < min_flop:
            return False
    return True


def action_respecting_param_floor(
    env,
    action: torch.Tensor,
    legal: torch.Tensor,
    compression_rates: Dict[int, float],
    min_ratio: float,
    device,
) -> torch.Tensor:
    """
    Keep the chosen action unless applying it would jump below the param floor
    (and the FLOP floor when ``SPECTRA_EVAL_MIN_FLOP_RATIO`` is on).

    Then pick the strongest legal prune whose dry-run still stays on every
    active floor; otherwise identity. Look-ahead is on whenever a param or
    FLOP floor is live (``SPECTRA_EVAL_LOOKAHEAD=0`` restores the leaky
    Path 3 walk). Without it, one residual 0.8 jumps past 0.70 params to
    ~0.60, or past 0.72 FLOPs to ~0.55.
    """
    identity = identity_action_index(compression_rates)
    min_flop = eval_min_flop_ratio()
    idx = int(action.item())
    rate = float(compression_rates[idx])
    if abs(rate - 1.0) < 1e-9:
        return action
    if _rate_respects_eval_floors(env, rate, min_ratio, min_flop):
        return action
    legal_idx = legal.nonzero(as_tuple=False).flatten().tolist()
    prune_opts = sorted(
        (
            (int(i), float(compression_rates[int(i)]))
            for i in legal_idx
            if abs(float(compression_rates[int(i)]) - 1.0) >= 1e-9
        ),
        key=lambda item: item[1],
    )
    for cand_i, cand_rate in prune_opts:
        if _rate_respects_eval_floors(env, cand_rate, min_ratio, min_flop):
            return torch.tensor([cand_i], device=device)
    return torch.tensor([identity], device=device)


def action_preferring_param_per_flop(
    env,
    action: torch.Tensor,
    legal: torch.Tensor,
    compression_rates: Dict[int, float],
    min_ratio: float,
    device,
) -> torch.Tensor:
    """
    Among floor-legal prune rates, pick the highest Δparams/ΔFLOPs.

    Skip (identity) if that ratio is below 1: the cut would spend more of the
    FLOP budget than of the parameter budget, which is how skinny ResNet-56
    stops at ~91% params when the FLOP floor is 0.70.
    No-op when the FLOP floor is off.
    """
    identity = identity_action_index(compression_rates)
    min_flop = eval_min_flop_ratio()
    if min_flop <= 0:
        return action
    cur_p = float(env.param_ratio())
    cur_f = float(env.flops_ratio())
    best_i = identity
    best_score = -1.0
    for i in legal.nonzero(as_tuple=False).flatten().tolist():
        rate = float(compression_rates[int(i)])
        if abs(rate - 1.0) < 1e-9:
            continue
        if not _rate_respects_eval_floors(env, rate, min_ratio, min_flop):
            continue
        preview = getattr(env, "preview_ratios", None)
        if callable(preview):
            prev_p, prev_f = preview(rate)
        else:
            prev_p = env.preview_param_ratio(rate)
            prev_f = env.preview_flops_ratio(rate)
        dp = cur_p - float(prev_p)
        df = cur_f - float(prev_f)
        if dp <= 1e-12:
            continue
        score = 1e9 if df <= 1e-12 else dp / df
        if score > best_score + 1e-12:
            best_score = score
            best_i = int(i)
    if best_i == identity or best_score < 1.0 - 1e-12:
        return torch.tensor([identity], device=device)
    return torch.tensor([best_i], device=device)


def eval_policy_name() -> str:
    """
    Eval action source: ``actor`` (learned DRL) or a rate heuristic (``l1`` / ``mild`` /
    ``random``). All four share the same prune + fine-tune + floor loop; only the *rate*
    picker changes. ``l1`` here means greedy strongest cut, not a different ranking.
    """
    return os.environ.get("SPECTRA_EVAL_POLICY", "actor").strip().lower() or "actor"


def eval_deterministic() -> bool:
    """
    Evaluate the frozen policy deterministically: ``argmax`` instead of ``sample``,
    and the actor/critic in ``eval()`` so encoder dropout is off.

    Default off so already-quoted TEST rows stay reproducible. Sampling a Categorical
    at test time reports a *mixture*, not the learned policy: at the entropy these
    agents converge to (~0.88 of ln 3) roughly a third of steps take a non-argmax rate,
    and one aggressive rate on a narrow layer is unrecoverable. See ledger §54.
    """
    raw = os.environ.get("SPECTRA_EVAL_DETERMINISTIC", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def state_align_next() -> bool:
    """
    Mark the *next* prunable row in the post-step state (default off).

    ``NetworkEnv.step`` historically encoded the layer that was just pruned, then
    incremented ``row_idx``. The actor therefore chose the next rate from the
    previous layer's marker and action-cost slots. Frozen actors were trained
    that way — leave this off when replaying them. New trains pin
    ``SPECTRA_STATE_ALIGN=next``.
    """
    raw = os.environ.get("SPECTRA_STATE_ALIGN", "prev").strip().lower()
    return raw in ("next", "1", "true", "yes", "on")


def reward_needs_flops() -> bool:
    """FLOP probes are only required for the ½ρ_w+½ρ_f unified / prefer mix."""
    mode = os.environ.get("SPECTRA_REWARD_MODE", "neon").strip().lower()
    return mode in ("structural_unified", "structural_prefer")


def skip_eval() -> bool:
    """Skip both in-job eval walks. Use when a chained child quotes ``eval_test``."""
    raw = os.environ.get("SPECTRA_SKIP_EVAL", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def skip_eval_train() -> bool:
    """Skip the duplicated train-loader prune+FT walk at eval.

    ``eval_train`` then ``eval_test`` are two full prune+FT walks from the
    pristine checkpoint. Both fine-tune on the train loader; they differ
    mainly in the final accuracy loader. Paper quotes ``eval_test`` only.
    Default off so running jobs and already-quoted walks stay unchanged.
    Skip-train sbatch profiles turn this on (``SPECTRA_SKIP_EVAL_TRAIN=1``).
    """
    raw = os.environ.get("SPECTRA_SKIP_EVAL_TRAIN", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def set_policy_eval_mode(*models) -> None:
    """Put actor/critic in inference mode (no-op unless deterministic eval is on)."""
    if not eval_deterministic():
        return
    for model in models:
        if model is not None:
            model.eval()


def policy_action(dist: Categorical, legal: torch.Tensor, *, device) -> torch.Tensor:
    """Action from the (masked) frozen policy: argmax under deterministic eval, else sample."""
    masked = apply_action_mask(dist, legal)
    if not eval_deterministic():
        return masked.sample()
    probs = masked.probs
    while probs.dim() > 1:
        probs = probs[0]
    return probs.argmax().reshape(1).to(device)


def heuristic_eval_action(
    legal: torch.Tensor,
    compression_rates: Dict[int, float],
    *,
    policy: str,
    device,
) -> torch.Tensor:
    """
    Pick a discrete compression rate without the actor.

    The environment already ranks filters by magnitude inside each chosen layer
    (Li et al. 2017 L1 by default; see ``src/pruning.py``). These baselines only choose
    *how hard* to prune the current layer — the same action menu, fine-tune budget,
    illegal-action mask, and parameter floor as DRL eval. That is the fair comparison
    for "did the agent learn a better *schedule* than a heuristic?"

    l1 / aggressive / uniform: strongest legal prune (lowest rate < 1).
        The name ``l1`` is historical: it is *greedy rate selection*, not a different
        ranking. Filters are still ranked by ``filter_importance``.
    mild: prefer 0.9 if legal, else strongest prune.
    mildest: weakest legal prune (highest rate < 1) — the 0.95 walk when the menu has 0.95;
        pair with ``SPECTRA_ACTION_DEDUPE=1`` so 0.95 is only legal where it is finer than 0.9.
    random: uniform among legal non-identity actions.
    """
    identity = next(
        (i for i, r in compression_rates.items() if abs(float(r) - 1.0) < 1e-9),
        0,
    )
    legal_idx = legal.nonzero(as_tuple=False).flatten().tolist()
    prune_idx = [
        int(i) for i in legal_idx
        if abs(float(compression_rates[int(i)]) - 1.0) >= 1e-9
    ]
    if not prune_idx:
        return torch.tensor([identity], device=device)

    name = (policy or "l1").strip().lower()
    if name in ("random", "uniform_random"):
        pick = prune_idx[int(torch.randint(0, len(prune_idx), (1,)).item())]
        return torch.tensor([pick], device=device)
    if name == "mildest":
        weakest = max(prune_idx, key=lambda i: float(compression_rates[i]))
        return torch.tensor([weakest], device=device)
    if name in ("mild", "l1_mild"):
        nines = [i for i in prune_idx if abs(float(compression_rates[i]) - 0.9) < 1e-9]
        if nines:
            return torch.tensor([nines[0]], device=device)
    best = min(prune_idx, key=lambda i: float(compression_rates[i]))
    return torch.tensor([best], device=device)


def critic_huber_delta() -> float:
    """Smooth-L1 beta for critic; override with SPECTRA_CRITIC_HUBER_DELTA (0 disables)."""
    return float(os.environ.get("SPECTRA_CRITIC_HUBER_DELTA", "100.0"))


def apply_action_mask(dist: Categorical, legal: torch.Tensor) -> Categorical:
    """Zero illegal probs and renorm; used for both sample and log_prob."""
    if legal is None or bool(legal.all()):
        return dist
    probs = dist.probs.clone()
    legal_b = legal
    while legal_b.dim() < probs.dim():
        legal_b = legal_b.unsqueeze(0)
    probs = probs * legal_b.to(dtype=probs.dtype)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return Categorical(probs=probs)


def sample_masked_action(
    dist: Categorical,
    legal: torch.Tensor,
    *,
    uniform: bool,
    device,
) -> torch.Tensor:
    """Sample from masked policy, or uniform over legal actions during warmup."""
    masked = apply_action_mask(dist, legal)
    if not uniform:
        return masked.sample()
    legal_idx = legal.nonzero(as_tuple=False).flatten()
    choice = legal_idx[torch.randint(0, legal_idx.numel(), (1,), device=device)]
    return choice
