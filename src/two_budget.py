"""
Two budgets at once (``SPECTRA_ALLOC_BUDGET=both``; phase A, 1 Dec 2026; default off): an allocation that lands on a
FLOPs fraction F and on a params fraction P together.

Every rule of ``alloc_walk.plan_targets`` has one size knob, the scale c of keep_g = clip(c · w_g, floor_g, 1), landed on
one budget. At equal FLOPs the plans then differ in the params they keep. Here a second knob θ tilts a plan's weights
along the groups' params-per-FLOPs ratio,

    w_g(θ) = w_g · r_g^(−θ),   r_g = (params cost share of g) / (FLOPs cost share of g),

so θ = 0 is the plan unchanged and θ > 0 cuts parameter-heavy groups harder. For every θ knob 1 lands the FLOPs target
as it does today, and θ is searched until the params land on P as well.

* **Flags.** ``SPECTRA_ALLOC_BUDGET=both`` with ``SPECTRA_ALLOC_PARAMS_TARGET=<P>``; F is the walk's FLOPs target
  (``SPECTRA_FIXED_TARGET=1``, ``SPECTRA_FIXED_TARGET_METRIC=flop``), named with P by the size point
  ``SPECTRA_EVAL_SIZE_POINTS=both:F,P`` (label ``size_both<F>_<P>``; ``fortify.eval_size_points``). ``alloc_walk.budget``
  reads ``both`` as the FLOPs budget, so every FLOPs path runs as it does under ``flops``; the params side is this module.
* **Weights.** A rule's own (``sens``, ``sens_cost``: ``alloc_walk.weights``; ``sens_thresh``: each group's pick at its
  threshold, the weights its landing takes) or the frozen plan agent's decoded ones (``agent`` / ``agent_sample``: the
  prior or the menu's blend times exp(z); the plain decoder's scores are tilted as scores, z_g − θ log r_g, the same
  tilt of its odds). ``uniform`` has one knob and is never tilted, and ``widths`` replays a table: both are reported
  where they fall. Every other kind is refused (``check``).
* **r_g.** log r_g is minus SAMENET's ``alloc_walk.tilt_direction`` at the origin's widths (reused): the cost models'
  FLOPs per channel over params per channel of g. A cost is linear in one group's width, so this is the ratio of the
  half cut's costs that ``group_sensitivity.group_sensitivity(..., costs=)`` measures (``ratios``), up to one factor
  common to all groups, which knob 1 absorbs.
* **Knob 1.** For a rule, ``alloc_walk._land`` itself (the bisection of c on the real one-shot cut, to the plan's FLOPs
  target); for the agent, its own decoder on the FLOPs cost model (``plan_agent.scale_decode`` / ``decode``). A tilted
  landing gets one more halving per factor of 2 the tilt adds to the weights' spread (``_iters``): the bisection is
  linear in c from 0 to 1 / min w, and a spread of e^9 would leave it three bits.
* **Knob 2.** θ is searched by SAMENET's ``alloc_walk.tilt_lambda`` (reused): 0 first, taken as it is when the plan is
  inside the band; then outwards on both sides over ``SCAN`` (to |θ| = 4), with ``ITERS`` halvings wherever two
  neighbours lie on opposite sides of the band. The kept params fall as θ rises, in steps (whole widths, floors, the
  walk's grid); the scan does not assume it, and the record says whether the plans tried were monotone and by how
  much they were not. Measured on thin ResNet-20, MobileNetV2 x0.75 and VGG-16 (CIFAR-100) at FLOPs 0.20 and 0.45, the
  params a plan keeps stop moving by |θ| = 2 (4 on VGG-16 towards more params): every group is at its floor or whole.
  A rule's search runs on the cost models (``_land_model``: ``_land``'s loop measured by ``FlopModel``), and the θ it
  finds is landed and cut for real; where the real params miss the band the search runs again with the band moved by
  the difference, up to ``ROUNDS`` real plans (SAMENET's ``_tilt_held`` scheme).
* **What is landed.** The plan the walk aims at: the one-shot plan after ``SPECTRA_ALLOC_GRID_ROUND`` puts it on the
  walk's grid (``_Site.aimed`` calls ``alloc_walk.grid_round_widths`` with ``_grid_round_state``'s arguments). Its FLOPs
  are at most F and, where the grid allows, no more than ``BAND`` less; θ puts its params in the same band under P
  (``band``). Without the grid rounding the plan keeps the undershoot less of both.
* **Whole widths.** On a thin network one grid step of a wide group moves the params by more than the band, and the
  plans step over it whatever θ is. The closest plan is then stepped on the walk's grid (``_Site.polish``: one group
  to its next grid width, or one down and one up, keeping the FLOPs in their band; the least important group down
  and the most important up), and the stepped plan is kept only when it lands for real. ``uniform`` and a replayed
  table are never stepped.
* **INFEASIBLE.** When no θ of the scan reaches the band (and no such step lands it) the plan closest to it is taken,
  the FLOPs still landed, and ``finish`` logs ``[alloc] both: INFEASIBLE ...`` with the gap and its direction (P below
  or above what the tilt reaches, or stepped over).
* **The walk.** ``NetworkEnv`` ends a fixed-target episode at the first network at or below both budgets
  (``walk_kept``: the larger of kept FLOPs and kept params, the params on the FLOPs target's scale), softening the last
  cut onto them (``walk_preview``). The params cap is P, or what the aimed plan keeps when that is more (``finish``): an
  INFEASIBLE plan, ``uniform`` and a replayed table then walk to their own params and stop, and never stall. A plan
  inside both bands therefore lands within ``BAND`` of F and of P. Each trajectory point carries the measure
  (``capture``), which is what the ``both`` size point reads, and ``landing`` says after the walk whether the cell is
  within 0.01 of both targets, or why not.

Not reused from SAMENET, and why: ``tilt_plan`` / ``TiltHold`` / ``_tilt_held`` hold a tilt at the params of a base
table (a ratio to that table's own params, measured for real and on the cost models); a free target P has no such
table, ``TiltHold.aimed`` rounds with the tilt's weights only (``uniform`` rounds by closeness, a table holds whole
groups), and ``TiltWalk`` predicts where a FLOPs-only walk stops, which the two-budget stop makes unnecessary.

The global RNG is put back after ``plan``, so at θ = 0 the walk and the recovery draw as under the rule alone.
"""

from __future__ import annotations

import math
import os
import statistics
import time

import src.channel_groups as channel_groups
import src.fortify as fortify
import src.group_sensitivity as group_sensitivity
import src.pruning as pruning
import src.utils as utils
from NetworkFeatureExtraction.src.ModelWithRows import ModelWithRows
from src import alloc_walk

BAND = alloc_walk.GRID_BAND  # a landed plan keeps at most its target and no more than this less (0.01), on both budgets
SCAN = (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0)  # the |θ| the search tries outwards from 0
ITERS = 16  # halvings between two neighbouring scan points on opposite sides of the band
ROUNDS = 3  # real plans beyond θ = 0, at most
POLISH_ROUNDS = 4  # grid steps (one group, or one down and one up) that may land a plan the search stepped over
LAND_ITERS, LAND_TOL = 16, 0.003  # knob 1's bisection: ``alloc_walk.plan_targets``' own defaults
LANDED_TOL = 0.01  # the realizable-arm rule: a cell lands within this of each target
RULE_KINDS = ("sens", "sens_cost", "sens_thresh")
AGENT_KINDS = ("agent", "agent_sample")
PLAIN_KINDS = ("uniform", "widths")  # one knob or none: reported where they fall, never tilted


def active() -> bool:
    """``SPECTRA_ALLOC_BUDGET=both`` (``fortify.alloc_both``)."""
    return fortify.alloc_both()


def params_target() -> float:
    """P: ``SPECTRA_ALLOC_PARAMS_TARGET``, a fraction in (0, 1), or the P of a ``both:F,P`` size point when the flag is
    unset. Refused (ValueError): neither, a value outside (0, 1), or a flag and a size point that disagree."""
    raw = os.environ.get("SPECTRA_ALLOC_PARAMS_TARGET", "").strip()
    value = None
    if raw:
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f"SPECTRA_ALLOC_PARAMS_TARGET={raw!r}: expected a fraction in (0, 1)") from None
        if not 0.0 < value < 1.0:
            raise ValueError(f"SPECTRA_ALLOC_PARAMS_TARGET={raw!r}: expected a fraction in (0, 1)")
    for kind_name, target in fortify.eval_size_points():
        if kind_name != "both":
            continue
        if value is None:
            value = float(target[1])
        elif abs(float(target[1]) - value) > 1e-9:
            raise ValueError(f"SPECTRA_ALLOC_PARAMS_TARGET={raw} and the size point both:{target[0]:g},{target[1]:g} "
                             "name two params targets")
    if value is None:
        raise ValueError("SPECTRA_ALLOC_BUDGET=both needs SPECTRA_ALLOC_PARAMS_TARGET=<params kept> (and the size "
                         "point SPECTRA_EVAL_SIZE_POINTS=both:<FLOPs kept>,<params kept>)")
    return value


def check(env, kind_name) -> float:
    """Refuse (ValueError), before anything is measured, a job the two-budget landing does not cover; returns P.
    Covered: the kinds of ``RULE_KINDS``, ``AGENT_KINDS`` and ``PLAIN_KINDS``, on a fixed-target walk measured in FLOPs
    whose target is F, with no ``SPECTRA_EVAL_SIZE_MATCH`` (it would end the walk at one size) and no size point but
    ``both:F,P`` (a ``flop:`` point would label, and keep for the recovery, the first network under F alone)."""
    kinds = RULE_KINDS + AGENT_KINDS + PLAIN_KINDS
    if kind_name not in kinds:
        raise ValueError(f"SPECTRA_ALLOC_BUDGET=both does not cover SPECTRA_ALLOC_KIND={kind_name}; it covers {kinds}")
    if getattr(env, "target_keep", None) is None or fortify.fixed_target_metric() != "flop":
        raise ValueError("SPECTRA_ALLOC_BUDGET=both needs SPECTRA_FIXED_TARGET=1 with SPECTRA_FIXED_TARGET_METRIC=flop: "
                         "the walk's FLOPs target is F, and the walk ends at or below both targets")
    if fortify.eval_size_match() is not None:
        raise ValueError("SPECTRA_ALLOC_BUDGET=both: SPECTRA_EVAL_SIZE_MATCH ends the walk at one size; name both "
                         "targets with SPECTRA_EVAL_SIZE_POINTS=both:<FLOPs kept>,<params kept> and leave it unset")
    for size_kind, target in fortify.eval_size_points():
        if size_kind != "both":
            raise ValueError(f"SPECTRA_ALLOC_BUDGET=both: the size point {size_kind}:{target:g} reads one budget; name "
                             "both targets with SPECTRA_EVAL_SIZE_POINTS=both:<FLOPs kept>,<params kept>")
        if abs(float(target[0]) - float(env.target_keep)) > 1e-9:
            raise ValueError(f"SPECTRA_ALLOC_BUDGET=both: the size point both:{target[0]:g},{target[1]:g} is not at "
                             f"the walk's FLOPs target x{float(env.target_keep):g}")
    return params_target()


# ------------------------------------------------------------------ the tilt


def ratios(costs) -> dict:
    """``{row: r_g}`` from ``{row: (params cost, FLOPs cost)}`` (``group_sensitivity.group_sensitivity``'s ``costs``):
    g's share of the summed params cost over its share of the summed FLOPs cost; 1 for a group without a positive
    cost on both."""
    live = [row for row in costs if float(costs[row][0]) > 0.0 and float(costs[row][1]) > 0.0]
    params, flops = sum(float(costs[row][0]) for row in live), sum(float(costs[row][1]) for row in live)
    return {row: (float(costs[row][0]) / params) / (float(costs[row][1]) / flops) if row in live else 1.0
            for row in costs}


def direction(fm, pm, rows, skip=()) -> dict:
    """``{row: d_g}``, the tilt's direction: d_g = −log r_g up to one constant, from the cost models at the origin's
    widths (``alloc_walk.tilt_direction``: log of g's FLOPs per channel over its params per channel, centred by its
    FLOPs-weighted mean, so that to first order a tilt moves no FLOPs and knob 1 stays where it was). 0 for a group
    without a positive slope on both models and for every row in ``skip`` (the groups a cut cannot narrow)."""
    return alloc_walk.tilt_direction(fm, pm, {row: int(fm.widths0[row]) for row in rows}, rows, skip=skip)


def tilted(w, d, theta) -> dict:
    """``{row: w_g · exp(θ d_g)}`` = w_g · r_g^(−θ) up to one factor; ``w`` itself at θ = 0."""
    if float(theta) == 0.0:
        return dict(w)
    clip = alloc_walk.TILT_Z_CLIP
    return {row: float(w[row]) * math.exp(max(-clip, min(clip, float(theta) * float(d[row])))) for row in w}


def shifted(z, d, theta) -> dict:
    """``{row: z_g + θ d_g}``: the same tilt for a decoder that takes scores (``plan_agent.decode``: its odds are
    exp(z_g + b), so adding θ d_g multiplies them by exp(θ d_g)); ``z`` itself at θ = 0."""
    if float(theta) == 0.0:
        return dict(z)
    return {row: float(z[row]) + float(theta) * float(d[row]) for row in z}


def _half(lo, hi) -> float:
    """Half the band's width, with a hair of slack so that a plan exactly on an edge counts as inside in floats."""
    return 0.5 * (float(hi) - float(lo)) + 1e-12


def _inside(value, lo, hi) -> bool:
    """``value`` within the band, by the test ``alloc_walk.tilt_lambda`` applies (a distance to the band's centre)."""
    return abs(float(value) - 0.5 * (float(lo) + float(hi))) <= _half(lo, hi)


def _miss(value, lo, hi) -> float:
    """How far ``value`` lies outside the band; 0 inside."""
    return 0.0 if _inside(value, lo, hi) else max(float(lo) - float(value), float(value) - float(hi))


def land_both(w, d, land, params_of, lo, hi, tilt=None, scan=SCAN, iters=ITERS, memo=None):
    """
    ``(θ, landing, report)``: the two-knob landing of the weights ``w`` (``{row: weight}``, a rule's or an agent's)
    along ``d`` (``direction``).

    ``land(weights)`` is knob 1: it lands the FLOPs target for one set of weights and returns the landing, whatever the
    caller needs of it. ``params_of(landing)`` is the fraction of the params that landing's plan keeps. θ is searched
    with ``alloc_walk.tilt_lambda`` over ``tilt(w, d, θ)`` (``tilted``; ``shifted`` for scores) until the params lie in
    [``lo``, ``hi``]: θ = 0 first, taken exactly when it is inside; then ±``scan`` outwards, the positive side first,
    with ``iters`` halvings wherever two neighbours lie on opposite sides of the band's centre; the first θ inside is
    returned. A plan moves in whole widths and may step over the band, and P may lie outside what the tilt reaches:
    then the θ whose params are closest to the centre of all those tried is returned (ties to the smaller |θ|).

    ``report``: ``theta``, ``params``, ``hit``; ``why`` (None on a hit; ``low`` when P lies below everything tried,
    ``high`` when above, ``step`` when the plans tried lie on both sides); ``tried`` (``{θ: params}``), ``monotone``
    (the params tried never rise with θ) and ``rise`` (the largest rise between two neighbouring θ tried; 0 when
    monotone). ``memo`` (a dict) keeps the landings between calls.
    """
    tilt = tilted if tilt is None else tilt
    tried = {} if memo is None else memo

    def at(theta):
        theta = float(theta)
        if theta not in tried:
            landing = land(tilt(w, d, theta))
            tried[theta] = (float(params_of(landing)), landing)
        return tried[theta][0]

    lo, hi = float(lo), float(hi)
    theta, params, hit = alloc_walk.tilt_lambda(at, _half(lo, hi), aim=0.5 * (lo + hi), bound=scan[-1], iters=iters,
                                                scan=scan)
    values = [tried[t][0] for t in sorted(tried)]
    why = None
    if not hit:
        why = "step" if min(values) < lo and max(values) > hi else ("low" if params > hi else "high")
    rise = max([0.0] + [b - a for a, b in zip(values, values[1:])])
    return theta, tried[theta][1], {"theta": float(theta), "params": float(params), "hit": bool(hit), "why": why,
                                    "tried": {t: tried[t][0] for t in sorted(tried)},
                                    "monotone": rise <= 1e-9, "rise": float(rise)}


def band(p_target, walk_target, plan_target, grid) -> tuple:
    """``(lo, hi)``: where the params of the plan the walk aims at must lie. On the walk's grid (``grid``) the plan
    keeps at most P and no more than ``BAND`` less, as ``alloc_walk.grid_round_widths`` leaves its FLOPs under F.
    Without the grid the plan undershoots: its FLOPs target is ``plan_target`` = F − the undershoot, and its params are
    centred the same distance under P, within ``BAND`` / 2."""
    if grid:
        return float(p_target) - BAND, float(p_target)
    centre = float(p_target) - (float(walk_target) - float(plan_target))
    return centre - 0.5 * BAND, centre + 0.5 * BAND


# ------------------------------------------------------------------ the network: cost models, the walk's grid, real cuts


class _Site:
    """What the landing reads of one origin: the plan and both cost models (a ``plan_agent.FlopModel`` built as
    ``_grid_round_state`` builds its own), the walk's grids and floors when ``SPECTRA_ALLOC_GRID_ROUND`` will round the
    plan (exactly as that function passes them to ``grid_round_widths``), and the origin's sizes."""

    def __init__(self, env, model, walk_target):
        from src import plan_agent
        started = time.perf_counter()
        self.shape = env._input_shape()
        mwr = ModelWithRows(model)
        self.groups = channel_groups.build_channel_groups(mwr.model) or []
        self.plan = group_sensitivity.group_plan(mwr, self.groups)
        self.fm = plan_agent.FlopModel(model, self.plan, self.shape, env.conf.device)
        self.pm = self.fm.pm
        self.rows = list(self.fm.rows)
        self.origin = {row: int(width) for row, width in self.fm.widths0.items()}
        self.params0 = float(utils.calc_num_parameters(model))
        self.flops0 = float(utils.calc_flops(model, self.shape))
        self.target = float(walk_target)
        self.grids = self.floors = None
        if fortify.alloc_grid_round() and fortify.action_menu() != "budget":
            passes = max(1, int(getattr(env.conf, "passes", 1) or 1))
            walks = alloc_walk.walk_grids(model, self.plan, env.conf.compression_rates_dict, passes, self.groups)
            floor = fortify.plan_min_width()
            self.floors = {row: max(1, int(round(alloc_walk.min_keep() * w0)), min(w0, floor))
                           for row, w0 in self.origin.items()}
            self.grids = {row: list(walks[row]["grid"]) for row in walks}
        self.pinned = None
        self.seconds = time.perf_counter() - started

    def aimed(self, widths, priority, kind_name) -> dict:
        """``{row: width}`` the walk aims at when ``_state`` holds the plan ``widths``: ``grid_round_widths`` with
        ``_grid_round_state``'s arguments (the cost model's kept FLOPs, the walk target, ``priority`` as the stepping
        order, the plan floors; a ``widths`` table's whole groups held), or the plan itself without the grid."""
        planned = {row: int(widths[row]) for row in self.rows if row in widths}
        if self.grids is None:
            return planned
        fixed = {row for row, width in planned.items() if width >= self.origin[row]} if kind_name == "widths" else set()
        rounded, _report = alloc_walk.grid_round_widths(planned, {row: list(self.grids[row]) for row in planned},
                                                        self.fm.kept, self.target, priority, fixed=fixed,
                                                        floors=self.floors)
        return rounded

    def polish(self, aimed, priority, lo, hi) -> tuple:
        """
        ``(widths, moves)``: the plan ``aimed`` (on the walk's grid) with its params stepped into [``lo``, ``hi``] on the
        cost models, for a plan whose whole widths step over the band whatever θ is (one grid step of a wide group of
        a thin network moves the params by more than the band). A step moves one group to its next grid width, up or
        down, or two groups at once, one down and one up; it must leave the kept FLOPs at most the walk target and no
        further under the band than they were. Each round takes the step that leaves the params closest to the band
        (ties: one group before two, then the least important group down and the most important up, by
        ``priority``), while that brings them closer, for at most ``POLISH_ROUNDS`` rounds. No group goes below its
        plan floor (or its width, when that is lower). ``moves`` counts the groups moved. The caller keeps the result
        only when it lands (``_plan``). Without the grid, or without a priority, nothing moves.
        """
        if self.grids is None or priority is None:
            return dict(aimed), 0
        rows = [row for row in self.rows if row in aimed]
        ladder = {row: sorted(self.grids[row]) for row in rows}
        rank = {row: k for k, row in enumerate(sorted(rows, key=lambda r: (float(priority[r]), self.rows.index(r))))}
        floor = {row: min(int(aimed[row]), int(self.floors.get(row, 1))) for row in rows}
        widths, moves, top = {row: int(aimed[row]) for row in rows}, 0, len(rows) - 1
        least = min(self.fm.kept(widths), self.target - BAND) - 1e-9
        for _ in range(POLISH_ROUNDS):
            miss = _miss(self.pm.kept(widths), lo, hi)
            if miss == 0.0:
                break
            up = {row: min((w for w in ladder[row] if w > widths[row]), default=None) for row in rows}
            down = {row: max((w for w in ladder[row] if floor[row] <= w < widths[row]), default=None) for row in rows}
            best = None
            trials = [({row: up[row]}, 1, top - rank[row]) for row in rows if up[row] is not None]
            trials += [({row: down[row]}, 1, rank[row]) for row in rows if down[row] is not None]
            trials += [({i: down[i], j: up[j]}, 2, rank[i] + top - rank[j]) for i in rows if down[i] is not None
                       for j in rows if j != i and up[j] is not None]
            for change, count, cost in trials:
                trial = {**widths, **change}
                if not least <= self.fm.kept(trial) <= self.target + 1e-9:
                    continue
                key = (_miss(self.pm.kept(trial), lo, hi), count, cost)
                if best is None or key < best[0]:
                    best = (key, trial)
            if best is None or best[0][0] >= miss:
                break
            widths, moves = best[1], moves + best[0][1]
        return widths, moves

    def sizes(self, model, table) -> tuple:
        """``(params, FLOPs)`` a widths table keeps of the origin's, cut for real in one shot."""
        from src import plan_agent
        full = {row: int(table.get(row, self.origin[row])) for row in self.origin}
        cut = alloc_walk.cut_to(model, self.plan, plan_agent.rates_of(full, self.origin), self.shape)
        out = utils.calc_num_parameters(cut) / self.params0, utils.calc_flops(cut, self.shape) / self.flops0
        del cut
        return out

    def probe(self, model) -> set:
        """The groups a cut cannot narrow (it masks them and leaves their width: ShuffleNetV2's streams), found by
        one real cut of every group to half its width; the cost-model landing holds them at their width."""
        if self.pinned is None:
            cut = alloc_walk.cut_to(model, self.plan, {row: 0.5 for row in self.rows}, self.shape)
            left = alloc_walk.group_widths(cut, self.rows)
            del cut
            self.pinned = {row for row in self.rows if left.get(row) == self.origin[row]}
        return self.pinned

    def measure(self, keeps) -> tuple:
        """``(kept FLOPs, widths)`` of the one-shot cut on the cost model: the widths ``cut_to`` leaves."""
        pinned = self.pinned or ()
        widths = {row: self.origin[row] if row in pinned or keeps[row] >= 1.0 - 1e-9
                  else pruning.target_width(self.origin[row], keeps[row]) for row in self.rows}
        return self.fm.kept(widths), widths


def _land_model(rows, w, floor, target, measure, iters, tol):
    """``alloc_walk._land``'s bisection of c with each c measured by ``measure`` (``keeps -> (kept fraction,
    widths)``, the cost model) instead of a real cut: ``(keeps, kept fraction, widths)``, the closest c found."""
    lo, hi = 0.0, 1.0 / min(w.values())
    best = None
    for _ in range(iters):
        c = 0.5 * (lo + hi)
        keeps = {row: min(1.0, max(floor[row], c * w[row])) for row in rows}
        frac, widths = measure(keeps)
        if best is None or abs(frac - target) < abs(best[1] - target):
            best = (keeps, frac, widths)
        if abs(frac - target) <= tol:
            break
        if frac > target:
            hi = c
        else:
            lo = c
    return best


def _spread(w) -> float:
    """log2 of the largest weight over the smallest."""
    return math.log2(max(w.values()) / min(w.values()))


def _iters(w, base) -> int:
    """The halvings knob 1 gets for the weights ``w``: ``LAND_ITERS`` for the plan's own (``base``), and one more
    per factor of 2 a tilt adds to their spread. c is bisected linearly from 0 to 1 / min w while the scale that lands
    stays near the untilted one, so each such factor costs the landing a bit."""
    return LAND_ITERS + max(0, int(math.ceil(_spread(w) - _spread(base))))


def _scale_of(keeps, w, floor):
    """The c of keeps = clip(c · w, floor, 1), read off the groups no clip holds (their median); None when a clip
    holds every group."""
    free = [keeps[row] / w[row] for row in keeps if floor[row] + 1e-12 < keeps[row] < 1.0 - 1e-12]
    return float(statistics.median(free)) if free else None


def _rule_family(site, model, info, target):
    """``(w, tilt, land_model, land_real)`` of a rule's plan ``info``: the weights its landing took
    (``alloc_walk.weights`` of its sensitivities and costs, or ``sens_thresh``'s picks), ``plan_targets``' keep
    floors, and knob 1 on the cost models (``_land_model``) and for real (``alloc_walk._land``, as the rule itself).
    A landing is ``(keeps, kept FLOPs, widths, c)``. Refused (RuntimeError) when the weights and floors rebuilt here
    do not give the plan's own keeps for one c: the tilt would then start from another plan."""
    rows, kind_name = site.rows, info["kind"]
    if kind_name == "sens_thresh":
        w = {row: float(info["weights"][row]) for row in rows}
    else:
        cost = {row: float(info["cost"][row]) for row in rows} if kind_name == "sens_cost" else None
        w = alloc_walk.weights(kind_name, {row: float(info["sens"][row]) for row in rows}, float(info["alpha"]),
                               cost=cost)
    keep_floor, min_width = alloc_walk.min_keep(), fortify.plan_min_width()
    floor = {row: keep_floor for row in rows}
    if int(min_width) > 1:
        for row in rows:
            floor[row] = max(keep_floor, min(1.0, int(min_width) / float(site.origin[row])))
    keeps, c = info["keeps"], _scale_of(info["keeps"], w, floor)
    if c is not None and any(abs(keeps[row] - min(1.0, max(floor[row], c * w[row]))) > 1e-9 for row in rows):
        raise RuntimeError(f"two budgets: the {kind_name} weights and floors rebuilt here do not give the plan's keeps; "
                           "the rule's landing has changed")

    def size(m):
        return utils.calc_flops(m, site.shape)

    def land_model(x):
        landed = _land_model(rows, x, floor, target, site.measure, _iters(x, w), LAND_TOL)
        return landed + (_scale_of(landed[0], x, floor),)

    def land_real(x):
        landed = alloc_walk._land(model, site.plan, rows, x, floor, target, size, site.flops0, site.shape,
                                  _iters(x, w), LAND_TOL)
        return landed + (_scale_of(landed[0], x, floor),)

    return w, tilted, land_model, land_real


def _agent_family(site, info, target, widths):
    """``(w, tilt, land, land)`` of the frozen agent's plan ``info`` (``plan_agent.plan_for_env``'s): its decoded
    weights and its own decoder on the FLOPs cost model, which is the agent's real landing too (no cut is bisected).
    Under the residual or the menu the weights are the prior's (the blend's) times exp(z), z squashed by the trust
    region, landed by ``scale_decode``; the plain decoder's are its scores, tilted as scores and landed by ``decode``.
    k_min is the checkpoint's and the width floor the one ``plan_for_env`` decoded with. Refused (RuntimeError) when
    the decoder rebuilt here does not give ``widths`` at θ = 0."""
    from src import plan_agent
    rows, fm = site.rows, site.fm
    blob = plan_agent.read_blob(plan_agent.ensemble_paths(alloc_walk.agent_path())[0])
    k_min, min_width = float(blob.get("k_min", alloc_walk.min_keep())), int(info.get("min_width", 1))
    z = {row: float(info["sens"][row]) for row in rows}

    def landed(decoded_widths, decoded, knob):
        keeps = {row: decoded_widths[row] / float(site.origin[row]) for row in rows}
        return keeps, float(decoded["kept"]), dict(decoded_widths), float(decoded[knob])

    if str(info.get("residual", "off")) == "off":
        w, tilt = z, shifted

        def land(x):
            decoded_widths, decoded = plan_agent.decode([x[row] for row in rows], fm, target, k_min,
                                                        min_width=min_width)
            return landed(decoded_widths, decoded, "b")
    else:
        prior, clip = info["prior"], plan_agent.Z_CLIP
        zmax = float(prior.get("zmax", 0.0))
        eff = {row: plan_agent.trust_score(v, zmax) for row, v in z.items()} if zmax > 0 else z
        w = {row: float(prior["weights"][row]) * math.exp(max(-clip, min(clip, eff[row]))) for row in rows}
        tilt = tilted

        def land(x):
            decoded_widths, decoded = plan_agent.scale_decode(x, fm, target, k_min, min_width=min_width)
            return landed(decoded_widths, decoded, "c")

    if land(w)[2] != {row: int(widths[row]) for row in rows}:
        raise RuntimeError("two budgets: the agent's decoder rebuilt here does not give its own plan at theta = 0; "
                           "plan_agent.plan_for_env has changed")
    return w, tilt, land, land


# ------------------------------------------------------------------ the plan (alloc_walk._state's hooks)


def plan(env, model, widths, info, walk_target, target):
    """
    ``(widths, info)`` for ``alloc_walk._state`` under ``SPECTRA_ALLOC_BUDGET=both``: the plan its kind has just made
    at the FLOPs target alone, landed on the params target as well. ``walk_target`` is F and ``target`` the plan's own
    FLOPs target (F less the undershoot).

    The plan the walk aims at (``_Site.aimed``) is cut for real once. A ``PLAIN_KINDS`` plan, and any plan whose params
    are already inside the band (``band``), is returned as it is with θ = 0. Otherwise the kind's weights are tilted
    and θ is searched (``land_both``; the module docstring says how), each real plan's params read off a real one-shot
    cut of the plan the walk aims at; the real plan closest to the band is taken (inside it when one is; ties to the
    smaller |θ|). A plan still outside the band is stepped on the walk's grid (``_Site.polish``), and the stepped plan
    replaces it when its real cut is inside. ``info`` is a copy with the new ``kept`` (FLOPs) and ``keeps``, and one key
    ``both``: the two targets, the band, θ, knob 1, the weights the plan was landed with (None at θ = 0:
    ``alloc_walk.grid_priority`` then steps by the kind's own), the direction, the plan the grid rounding will make
    (``rounded``) and the plan the walk is to aim at (``aimed``: the same, or the stepped one, ``polished`` groups
    moved) with its real params and FLOPs, what the plan keeps untilted, whether it is inside the band and why not,
    the plans tried, and ``record``, the part ``alloc_plan`` carries. The global RNG is put back before returning.
    """
    rng = alloc_walk.rng_snapshot()
    try:
        return _plan(env, model, widths, info, walk_target, target)
    finally:
        alloc_walk.rng_restore(rng)


def _plan(env, model, widths, info, walk_target, target):
    started = time.perf_counter()
    kind_name, p_target = info["kind"], params_target()
    site = _Site(env, model, walk_target)
    rows = site.rows
    lo, hi = band(p_target, walk_target, target, site.grids is not None)

    def real(table, priority):  # the plan the walk aims at, with what it keeps for real
        aimed = site.aimed(table, priority, kind_name)
        params, flops = site.sizes(model, aimed)
        return aimed, float(params), float(flops)

    aimed, params, flops = real(widths, alloc_walk.grid_priority(info, rows))
    alone = {"params": params, "flops": flops}
    pick = {"theta": 0.0, "landing": None, "weights": None, "aimed": aimed, "params": params, "flops": flops}
    d, memo, plans, report = None, {}, [pick], None
    if kind_name not in PLAIN_KINDS and not _inside(params, lo, hi):
        if kind_name in RULE_KINDS:
            site.probe(model)
            w, tilt, land_model, land_real = _rule_family(site, model, info, target)
        else:
            w, tilt, land_model, land_real = _agent_family(site, info, target, widths)
        d = direction(site.fm, site.pm, rows, skip=site.pinned or ())

        def model_params(landing):  # the same plan's params on the cost models
            return site.pm.kept(site.aimed(landing[2], landing[4], kind_name))

        def model_land(x):
            return land_model(x) + (x,)

        # the cost models' own answer at θ = 0 stands in for the kind's plan, so a model that does not follow the real
        # cuts shows as a bias and moves the band, as in every later round
        base = model_land(w)
        memo[0.0] = (float(site.pm.kept(site.aimed(base[2], alloc_walk.grid_priority(info, rows), kind_name))), base)
        bias = params - memo[0.0][0]
        for _ in range(ROUNDS):
            theta, _landing, report = land_both(w, d, model_land, model_params, lo - bias, hi - bias, tilt=tilt,
                                                memo=memo)
            if any(p["theta"] == theta for p in plans):
                break
            x = tilt(w, d, theta)
            landing = land_real(x)
            aimed_t, params_t, flops_t = real(landing[2], x)
            plans.append({"theta": float(theta), "landing": landing, "weights": x, "aimed": aimed_t,
                          "params": params_t, "flops": flops_t})
            if _inside(params_t, lo, hi):
                break
            bias = params_t - report["params"]
        pick = min(plans, key=lambda p: (_miss(p["params"], lo, hi), abs(p["theta"])))
    rounded, polished = dict(pick["aimed"]), 0
    if kind_name not in PLAIN_KINDS and not _inside(pick["params"], lo, hi):
        # whole widths stepped over the band: a few grid steps around the closest plan, kept only if they land for real
        order = pick["weights"] if pick["weights"] is not None else alloc_walk.grid_priority(info, rows)
        bias = pick["params"] - site.pm.kept(pick["aimed"])
        stepped, moves = site.polish(pick["aimed"], order, lo - bias, hi - bias)
        if moves:
            params_s, flops_s = (float(v) for v in site.sizes(model, stepped))
            if _inside(params_s, lo, hi):
                pick, polished = dict(pick, aimed=stepped, params=params_s, flops=flops_s), moves
    feasible = _inside(pick["params"], lo, hi)
    why = None
    if not feasible and kind_name in PLAIN_KINDS:
        why = "one knob" if kind_name == "uniform" else "table"
    elif not feasible:
        why = report["why"] or ("low" if pick["params"] > hi else "high")
    knob = None
    if pick["landing"] is not None:
        keeps, frac, widths, knob = pick["landing"]
        info = dict(info)
        info["kept"], info["keeps"] = float(frac), keeps
    both = {"kind": kind_name, "flops_target": float(walk_target), "params_target": float(p_target),
            "band": [float(lo), float(hi)], "grid": site.grids is not None, "theta": float(pick["theta"]),
            "knob": knob, "weights": pick["weights"], "d": d, "aimed": dict(pick["aimed"]), "rounded": rounded,
            "polished": int(polished), "params": float(pick["params"]), "flops": float(pick["flops"]), "alone": alone,
            "tilted": kind_name not in PLAIN_KINDS, "feasible": bool(feasible), "why": why,
            "gap": float(pick["params"] - p_target), "bound": float(SCAN[-1]), "model_plans": len(memo),
            "real_plans": len(plans), "monotone": None if report is None else bool(report["monotone"]),
            "rise": None if report is None else float(report["rise"]),
            "pinned": len(site.pinned or ()), "site": site, "seconds": time.perf_counter() - started}
    both["record"] = {key: both[key] for key in ("flops_target", "params_target", "theta", "knob", "flops", "params",
                                                 "feasible", "why", "gap", "polished")}
    return widths, {**info, "both": both}


def finish(env, net, entry, model, info, walk_target):
    """
    ``alloc_walk._state``'s last step under ``SPECTRA_ALLOC_BUDGET=both``, after any grid rounding: the walk's params
    cap, the ``[alloc] both:`` line and the ``alloc_both`` record.

    ``entry["widths"]`` is the plan the walk will aim at. It is the plan ``plan`` measured unless the two roundings
    disagree, which is logged as a WARNING and measured again with one real cut. A plan that ``plan`` stepped on the
    grid is written into the entry here (its widths and the grid watch's targets). ``entry["both"]`` gets the cap, P
    or what that plan keeps when that is more (``walk_kept`` then ends the walk on the plan's own params), with the
    targets and θ. An INFEASIBLE plan is named as such, with the gap and its direction.
    """
    both = info["both"]
    name = os.path.basename(str(net))
    site, p_target = both["site"], both["params_target"]
    walked = {row: int(entry["widths"][row]) for row in both["rounded"] if row in entry["widths"]}
    match = walked == both["rounded"]
    params, flops = both["params"], both["flops"]
    if match and both["polished"]:  # the grid steps that landed the params: the walk aims at the stepped plan
        walked = dict(both["aimed"])
        entry["widths"].update(walked)
        if "grid" in entry:
            entry["grid"]["targets"].update(walked)
    if not match:
        rng = alloc_walk.rng_snapshot()
        params, flops = (float(v) for v in site.sizes(model, walked))
        alloc_walk.rng_restore(rng)
    lo, hi = both["band"]
    feasible = both["feasible"] if match else _inside(params, lo, hi)
    cap = max(float(p_target), float(params))
    entry["both"] = {"cap": cap, "flops_target": float(walk_target), "params_target": float(p_target),
                     "theta": both["theta"], "params": float(params), "flops": float(flops), "feasible": bool(feasible),
                     "why": both["why"], "kind": both["kind"]}
    where = (f"FLOPs x{flops:.4f} (target x{walk_target:.3f}) and params x{params:.4f} (target x{p_target:.3f})")
    tail = (f"; the walk ends at or below both, params cap x{cap:.4f}; {both['model_plans']} plans on the cost models, "
            f"{both['real_plans']} cut; {both['seconds']:.1f} s"
            + (f"; {both['polished']} groups stepped on the walk's grid to land the params" if match and both["polished"]
               else "")
            + (f"; {both['pinned']} groups a cut cannot narrow" if both["pinned"] else "")
            + ("" if match else "; WARNING: the walk's plan is not the plan the search measured (measured again)"))
    if not both["tilted"]:
        what = "replays a table" if both["kind"] == "widths" else "has one size knob"
        utils.print_flush(f"[alloc] both: {name} {both['kind']} {what} and is not tilted: its plan keeps {where}, the "
                          f"params where they fall" + tail)
    elif feasible:
        how = (f"theta=0 (the {both['kind']} plan as it is)" if both["theta"] == 0.0 else
               f"theta={both['theta']:+.4f}" + ("" if both["knob"] is None else f", knob {both['knob']:.5g}")
               + f"; untilted the plan keeps params x{both['alone']['params']:.4f}")
        utils.print_flush(f"[alloc] both: {name} {both['kind']} plan keeps {where} at {how}" + tail)
    else:
        reach = {"low": f"below what theta in [-{both['bound']:g}, {both['bound']:g}] reaches",
                 "high": f"above what theta in [-{both['bound']:g}, {both['bound']:g}] reaches",
                 "step": "stepped over by the plans (whole widths)"}.get(both["why"], "not reached")
        utils.print_flush(
            f"[alloc] both: INFEASIBLE {name} {both['kind']}: the params target x{p_target:.3f} at FLOPs "
            f"x{walk_target:.3f} is {reach}; the closest plan, theta={both['theta']:+.4f}, keeps {where}, gap "
            f"{params - p_target:+.4f}; untilted the plan keeps params x{both['alone']['params']:.4f}" + tail)
    try:
        import src.run_recorder as run_recorder
        d, weights = both["d"], both["weights"]
        run_recorder.record(
            "alloc_both", network=str(net), kind=both["kind"], flops_target=float(walk_target),
            params_target=float(p_target), band=[float(lo), float(hi)], grid=both["grid"], theta=both["theta"],
            knob=both["knob"], flops=float(flops), params=float(params), alone=both["alone"], tilted=both["tilted"],
            feasible=bool(feasible), why=both["why"], gap=float(params - p_target), cap=cap, match=bool(match),
            polished=both["polished"] if match else 0,
            bound=both["bound"], model_plans=both["model_plans"], real_plans=both["real_plans"],
            monotone=both["monotone"], rise=both["rise"], pinned=both["pinned"], seconds=both["seconds"],
            rows={str(row): {"width": walked.get(row), **({"d": float(d[row])} if d else {}),
                             **({"weight": float(weights[row])} if weights else {})} for row in both["aimed"]})
    except Exception:  # noqa: BLE001 - the record is a convenience
        pass


# ------------------------------------------------------------------ the walk (NetworkEnv's and the runner's hooks)


def cap(env):
    """The kept params the fixed-target walk on ``env``'s network must also reach, or None when it has none: the plan's
    cap once ``finish`` has set it, and P itself before a plan exists (and for a walk that follows no plan)."""
    if getattr(env, "target_keep", None) is None or not active():
        return None
    entry = (getattr(env, "_alloc_walk", None) or {}).get(getattr(env, "selected_net_path", None)) or {}
    if entry.get("both"):
        return float(entry["both"]["cap"])
    return params_target()


def walk_kept(env, flops, params) -> float:
    """The walk's one measure of both budgets, on the FLOPs target's scale: the larger of the kept FLOPs and
    F · kept params / cap. It is at or below F exactly when the FLOPs are at or below F and the params at or below
    the cap, and it falls with every cut, so ``NetworkEnv``'s landing and its end of episode read it as they read
    the kept FLOPs. ``flops`` itself without a cap."""
    limit = cap(env)
    if limit is None:
        return float(flops)
    return max(float(flops), float(env.target_keep) * float(params) / limit)


def walk_preview(env, preview):
    """``NetworkEnv._land_on_target``'s preview under two budgets: ``walk_kept`` of the previewed cut (the env's
    preview caches both ratios of one dry-run cut). ``preview`` itself without a cap."""
    if cap(env) is None:
        return preview
    return lambda rate: walk_kept(env, preview(rate), env.preview_param_ratio(rate))


def capture(env, point) -> dict:
    """A trajectory point with ``both``, ``walk_kept`` of its kept FLOPs and params: what the size point ``both:F,P``
    reads (``fortify.size_point_reached``: the first point whose measure is at or below F)."""
    point["both"] = walk_kept(env, point["flop"], point["param"])
    return point


def landing(env, net_path, points):
    """
    One ``[alloc] both:`` line and an ``alloc_both_landing`` record after the walk: where it landed against both
    targets. The landing is the first trajectory point whose measure (``capture``) is at or below F. It is
    ``landed ... within 0.01 of both`` when its FLOPs are within ``LANDED_TOL`` under F and its params within
    ``LANDED_TOL`` of P; otherwise ``OFF TARGET`` with every reason known: the plan was INFEASIBLE or has one knob, the
    stall fallback fired, or the walk ended above its targets. Returns the record's fields, or None after one line when
    the check itself fails: it is a report, and must not cost the recovery that follows it.
    """
    try:
        return _landing(env, net_path, points)
    except Exception as error:  # noqa: BLE001 - a report must not end the eval
        utils.print_flush(f"[alloc] both: landing check unavailable for {os.path.basename(str(net_path))} "
                          f"({type(error).__name__}: {error})")
        return None


def _landing(env, net_path, points):
    name = os.path.basename(str(net_path))
    f_target, p_target = float(env.target_keep), params_target()
    entry = (getattr(env, "_alloc_walk", None) or {}).get(getattr(env, "selected_net_path", None)) or {}
    both = entry.get("both") or {}
    point = next((p for p in points if int(p.get("step", -1)) >= 0 and p.get("both") is not None
                  and float(p["both"]) <= f_target + 1e-12), None)
    last = point or (points[-1] if points else None)
    flop, param = (float(last["flop"]), float(last["param"])) if last else (1.0, 1.0)
    within = bool(point is not None and f_target - LANDED_TOL - 1e-9 <= flop <= f_target + 1e-9
                  and abs(param - p_target) <= LANDED_TOL + 1e-9)
    reasons = []
    if point is None:
        reasons.append("the walk ended above its targets")
    if both and not both["feasible"]:
        reasons.append({"one knob": "its plan has one size knob and is not tilted",
                        "table": "its plan replays a table and is not tilted"}.get(
                            both["why"], f"its plan was INFEASIBLE ({both['why']}: it keeps params x{both['params']:.4f})"))
    if entry.get("fallback"):
        reasons.append("the stall fallback cut past the plan")
    if point is not None and not within and not reasons:
        reasons.append("the plan and the walk's grid leave it there")
    where = (f"FLOPs x{flop:.4f} (target x{f_target:.3f}) params x{param:.4f} (target x{p_target:.3f}"
             + (f", cap x{both['cap']:.4f}" if both else "") + ")")
    if within:
        utils.print_flush(f"[alloc] both: {name} landed at step {int(point['step'])}: {where}; within "
                          f"{LANDED_TOL:g} of both")
    else:
        utils.print_flush(f"[alloc] both: OFF TARGET {name} "
                          + (f"landed at step {int(point['step'])}" if point is not None else "did not land")
                          + f": {where}; " + "; ".join(reasons))
    fields = {"network": str(net_path), "flops_target": f_target, "params_target": p_target, "flop": flop,
              "param": param, "landed": point is not None, "within": within, "reasons": reasons,
              "step": int(point["step"]) if point is not None else None, "cap": both.get("cap"),
              "theta": both.get("theta"), "fallback": bool(entry.get("fallback"))}
    try:
        import src.run_recorder as run_recorder
        run_recorder.record("alloc_both_landing", **fields)
    except Exception:  # noqa: BLE001 - the record is a convenience
        pass
    return fields
