# SPECTRA results history: every version and every idea, August to 4 December 2026

**For** Dr. Gilad Katz, at his request at the 1:1 of 4 December 2026: "a results document from the beginning to the end: all the versions and the ideas".
**About** Ido Paretsky's MSc thesis (Ben-Gurion University). SPECTRA (Structured Pruning & Efficient CNN Training Reinforcement Agent) is a deep-RL agent for structured CNN pruning. It is trained once, offline, on many networks, then frozen and applied to networks it never saw. It extends NEON (Hirsch & Katz, *Information Sciences* 2022), which did this for dense networks.
**Status: every number below is PRELIM.** No table is locked. Compiled on 4 December 2026 from the project's records; nothing new was run for it. Updated on 5 December with Section 8, a second look at the August–October decisions, and with §503 (the field's cheap recovery steps do not shorten recovery on our pool) and §504 (a chooser learned across networks picks the size or the depth share no better than simple rules) and §505 (filter choice at 1 epoch, re-measured with a decaying rate) in that section's table. Companion: [SPECTRA_CODE_FOR_GILAD.md](SPECTRA_CODE_FOR_GILAD.md), the code and its history.

## 1. Read first

1. **The question.** NEON's question, asked for structured CNN pruning: can one deep-RL agent, trained offline on many CNNs and frozen, allocate a parameter or FLOPs budget on unseen CNNs at least as well as the best training-free rule in the same pipeline, with no per-network search?
2. **Failed, August to 9 October.** We carried NEON's step-by-step ("walk") design over to CNNs. Every walk agent, through the tenth version, collapsed onto the mild heuristic: keep 90 % of every layer (§248). Its per-step reward could not tell the actions apart (§331).
3. **Worked, from 9 October.** One decision per network: a whole plan, learned as a contextual bandit. This plan agent learns: +2.35 points over the mild heuristic on its training network (§341), +2.20 on a held-out one (§346).
4. **Level, not above.** At five seeds the two agents of record (T6-fs for parameter budgets, T4-F for FLOPs budgets) sit at the rule fixed in advance for their budget type:
   - at every budget read inside their training range, on nine held-out networks (§405, §406);
   - at nine of ten CIFAR-10 literature points (§408);
   - at four of six CIFAR-100 and Tiny-ImageNet points (§418);
   - within 0.2 points on ImageNet (one seed, no call; §430).
5. **Why level** [inference from measurements]:
   - a 100-epoch recovery erases most allocation differences (§367, §368, §372, §398);
   - cheap training rewards misrank plans at deep budgets (§375);
   - the room above the best rule is small and network-specific: a per-network choice beats a family-keyed rule by only +0.20 (§488).
   - which filters survive matters (random filters lose 0.68 to L1 at the strongest rule's widths), but no existing criterion beats L1 after the full recovery (§496, 4 Dec); with a short recovery it does (§499: after 5 epochs FPGM beats L1 by +0.57, random loses 3.10).
6. **Transfer program, 15 to 30 November**, on CIFAR-100 networks chosen because room exists:
   - the broad-catalog FLOPs agent is level with the rule fixed in advance (§440);
   - an agent that blends four rules ties the strongest one by choosing it (§441);
   - a recalibrated threshold rule (rarF) became the strongest rule, and no agent that only narrows layers passed it (§464, §481, §483, §485).
7. **Gilad's 23 November ideas, as recorded.**
   - Early-training signals in the style of NAP2-v2, used as a judge of plans, rank them no better than the validation read they are built on (§476).
   - The equilibrium reward works only when read after recovery (§455).
   - A learned per-network size does not beat copying the nearest training network's size (§468).
   - Backtracking was not run.
8. **Worked, 1 to 3 December.** Remove whole residual blocks, shallowest first, before the rule narrows the rest. On 12 networks never used:
   - the depth rule is +1.02 [+0.24, +1.91] above rarF;
   - the frozen depth-aware agent is +0.99 [+0.25, +1.83] above it (§492);
   - at equal FLOPs the depth networks also run 1.27× to 1.33× faster (§493; small CIFAR networks, eager PyTorch).
9. **But** the gain has three limits:
   - the agent equals the rule (−0.03, §492): it learned a rule rather than beating one;
   - the gain is a thin-network effect, and may belong partly to the family of checkpoints it was found on: at the same 16 channels it is level on our thin-res-net checkpoints and −1.85 on chenyaofo's (§498, 4 Dec);
   - at Table 1's standard-width literature points, depth is behind the rule at four of five (§495, 4 Dec).
10. **Where we stand.** One frozen agent per budget type, level with the best rule fixed in advance wherever read, at minutes per network (§419), and above the strongest rule only where it learned a rule: depth on thin residual networks.

## Contents

1. [Read first](#1-read-first)
- [How to read the numbers](#how-to-read-the-numbers)
2. [Timeline](#2-timeline)
3. [Phase by phase](#3-phase-by-phase): ten phases, following the glossary's sections 1 to 11, then 1 to 4 December
4. [Every agent and every rule against its comparator](#4-every-agent-and-every-rule-against-its-comparator)
5. [The literature head-to-head](#5-the-literature-head-to-head)
6. [Every idea tried](#6-every-idea-tried)
7. [What is open on 4 December](#7-what-is-open-on-4-december)
8. [A second look at August to October (5 December)](#8-a-second-look-at-august-to-october-5-december)

## How to read the numbers

**Where the numbers live.**
- "§N" is section N of `docs/paper/RESULTS_LEDGER.md`.
- A "queue row" is a registration in `docs/SITTING_GPU_QUEUE.md`, committed before any GPU job.
- Codenames are decoded at first use, and all of them in `docs/GLOSSARY_CHRONOLOGICAL.md`.

**The four reads.** Every arm gets one structural cut and the same recovery, then four changes in points of top-1 accuracy:
- **TEST 5k** (the headline): a fixed 5,000-image half of the test set that no choice ever reads;
- **val**: the other half, used for every choice;
- **10k**: both halves;
- **honest**: TEST 5k minus the unpruned network's own change under the same recovery.

**Contrasts.** "A − B" is paired by seed; positive favours A. Brackets give a 95 % bootstrap interval over networks × seeds. **Equal FLOPs** fixes FLOPs kept and leaves parameters free; **equal params** is the reverse. κ is the budget, the fraction of params or FLOPs kept. C10 and C100 are CIFAR-10 and CIFAR-100.

**Calls** are verdicts registered before the run.
- Agent against rule: within ±0.3 is level (AT-PRIOR); +0.3 or more is above (BEATS-PRIOR); −0.3 or less is below (BELOW-PRIOR).
- Pooled over nine networks, "above" also needs 6 of 9 positive.
- From 15 November: GAIN, LEVEL or LOSS by an exact Wilcoxon test (±0.2 minimum, Holm-adjusted).
- Other call words are decoded where they appear.

**Labels.**
- **PRELIM**: every result here.
- **[inference]**: our interpretation, not a measurement.
- **Not ledgered**: stamped in its queue row only.
- Rows before 29 September used a legacy protocol whose validation images came from the training split (§141). They do not compare with later rows.

**The recovery.** Since 10 October every row uses G2 (§348): SGD, cosine from lr 0.1, batch 256, 100 epochs, last epoch kept, GPU crop and flip, CUDA graphs. The final tables also run it deterministically (§397, §401).

## 2. Timeline

```mermaid
timeline
    title SPECTRA from the walk agents to 4 December 2026
    section Walk agents
        August : NEON walk design moved to CNNs : real structural cuts and full network recovery : first frozen walk agent fails on a thin ResNet
        September : PPO walk agents v2 to V7 all copy the keep 90 percent heuristic : NEON layer replacement fails on CNN groups : memorized validation found, clean protocol on 29 Sep
        30 Sep to 9 Oct : allocation is a real lever on thin ResNets : one fast recovery recipe G2 : last walk agent v10 collapses
    section Plan agent
        9 to 14 Oct : whole plan as the action, the agent learns : FLOPs agent as a bounded correction to its rule : level with the rules on nine networks
        15 Oct to 14 Nov : agents of record T6-fs and T4-F : level at five seeds and at literature points : 8 minutes per network : room only on some networks
    section Transfer program
        15 to 20 Nov : broad catalog agent level with the rule : rule blending agent ties the threshold rule : sealed test set built
        20 to 25 Nov : recalibrated threshold rule rarF : first tests of Gilad ideas : final agent behind rarF
        25 to 30 Nov : judges, size head, reward ladder, learner audit : no learned component passes the rule
    section Depth
        1 to 3 Dec : remove whole residual blocks : rule and frozen agent +1.0 above rarF on 12 unseen networks : the agent equals the rule
        4 Dec : depth behind at standard width literature points : a thin network effect
```

## 3. Phase by phase

Every table is PRELIM. Section 4 collects all the agent rows.

### Phase 1, August: NEON's design moved to CNNs (glossary §1, §2)

**Question.** Can NEON's frozen layer-by-layer pruner work where whole channels go, layers are coupled and a recovery fine-tune follows?

**What ran.** The first CNN walk agent. An episode visits each prunable layer twice: it picks a keep rate, the layer's coupled channel group is cut, and the network is fine-tuned.
- Reward: NEON's tolerance reward, with an allowed validation drop τ = 10 points. Learner: A2C. State: a small Transformer over per-layer tokens.
- 10 CIFAR-10 training networks; held-out networks read frozen.
- On 11 August per-filter information was dropped from the agent's input, for scale and because the action was a rate (overview Section 0, item 8).

| Finding (legacy protocol) | Number | § |
|---|---|---|
| Inherited code left tensor shapes unchanged and fine-tuned for zero epochs | real structural rebuilds from then on | §11 |
| Fine-tuning only the cut layer (NEON's freeze) | 0 of 32 cuts recovered; a full-network 40-epoch fine-tune made CIFAR-10 recoverable | §12 |
| Frozen 10-network walk agent, three seeds | inside τ on similar and unlike CIFAR-10 families; the thin ResNet-56 ×4 misses: −15.9 / −16.2 / −17.2 at 0.70 of params | §3 to §6 |
| Encoders; catalog size | four encoders all about −24 on that network; 3 → 10 training networks helped, 24 reversed it | §16, §17 |
| Held-out datasets | Digit-MNIST LeNet gained accuracy; SVHN ResNet-20 at a new width stayed inside τ | §22, §23 |
| CIFAR-100 (Gilad's push, 3 Sep) | every real cut broke τ, so the reward taught "never prune" | §21, §52, §55 |
| Provenance audit, 4 Sep | the frozen policy had been sampled with dropout on; "prefer" arms bypassed the agent; by argmax the hard network was −25.2 at 0.667 params | §54 |

"Thin" means a first stage of w channels (w, 2w, 4w per stage) against the standard 16, 32, 64. "ResNet-56 ×4" has 4, 8 and 16.

**Concluded.**
- The pipeline became real.
- The frozen walk agent held τ on easy networks and failed on the hard one.
- Some early wins were artifacts.

### Phase 2, mid-August to 29 September: the PPO walk agents and the recovery experiments (glossary §3 to §5)

**Question.** Could a different learner (PPO), reward, action head or probe make the walk agent learn anything other than the mild heuristic? Can NEON's layer replacement serve as the CNN recovery?

**What ran.** v2 (the first PPO campaign); v3 (a menu of ranking criteria: FPGM, SVD, BN-scale); V4 (rate and ranking as two decisions); V6 (an in-band linear reward, replacing a cube-root scale that had made "keep 90 %" the safe choice); V7 (an area training probe, a budget-priced action with STOP, group tokens); and recoveries with no agent.

None of these agents beat the mild heuristic. Their rows are in Section 4.1 (§77, §102, §135, §339).

| Study (legacy protocol) | Result | § |
|---|---|---|
| NEON's throw-away recovery (C-G: redraw the cut group, train it alone) | killed on every construction (thin ResNets, ResNet-56, VGG-16) | §156, §163, §176 to §187 |
| A-LSQ (He et al. 2017); C-PCA (a generated layer); BN recalibration; AdamW and RAdam schedules | none adopted: A-LSQ kinder on one network (−6.2 against −6.6 at 0.923 kept) and worse on the others; C-PCA worse everywhere; BN recalibration no gain; both schedules fail the thin-network control | §126 to §130 |
| Memorized validation (28 Sep) | val came from training images: unpruned val 1.000 / 1.000 / 0.999 against TEST 0.943 / 0.936 / 0.739; every reward had read it | §141 |
| Census under the clean protocol | 0 of 343 cut points with a positive change on six full-width networks | §147 |

**Protocol rebuilt, 29 September** (§141 to §152):
- disjoint 5k val and TEST halves;
- a long final fine-tune with an origin control (the honest change);
- a pinned batch size and saved candidates.

**Concluded.**
- No walk agent left the mild heuristic.
- NEON's layer replacement does not carry over to coupled CNN groups. Keeping the surviving filters and fine-tuning the whole network stays the recovery.

### Phase 3, 30 September to 9 October: the allocation lever, one recovery recipe, the last walk agent (glossary §6, first part)

**Question.** After a long recovery, does the allocation (channels kept per layer) matter? Which single recovery is fair and fast? Why did the walk agents collapse?

**What ran.** Walks that follow a no-agent rule to a fixed size (waves 8 to 27). The rules:
- the sensitivity rule (sens): each group's loss rise at a half-width cut tilts its keep (from PFEC, Li et al. 2017);
- the even cut (uniform);
- the keep-streams rule (inner): residual streams whole, the rest even;
- mild.

They ran on the thin ResNet-56 ×4, DepGraph's ResNet-56, DepGraph's VGG-19 CIFAR-100 and MobileNetV2 ×0.5, beside DepGraph's own widths, the recovery waves and v10.

| Study | Contrast | TEST 5k | val | 10k | Call | § |
|---|---|---|---|---|---|---|
| Thin ResNet-56 ×4, params 0.6, 5 seeds, cosine recovery | sens − uniform | +0.96 (SD 0.46) | +1.10 | +1.03 | SURVIVES | §254, §307 |
| The same | sens − inner | −0.34 | | +0.03 | STRUCTURAL: the lever is keeping streams whole | §271, §321 |
| VGG-19 C100, params 0.6, 2 seeds | sens − uniform | +2.77 | +3.44 | +3.11 | SENS-MATTERS, with 1.36× the FLOPs | §279 |
| The same at equal FLOPs | sens − uniform | +0.11 | +0.51 | +0.31 | FLOPS-ONLY | §305 |
| DepGraph ResNet-56, params 0.47 | sens − uniform | 0.00 | | +0.06 | ABSORBED | §299 |
| MobileNetV2 ×0.5, params 0.6, 5 seeds | sens − uniform | +0.308 | | | WEAK | §345 |
| DepGraph's own widths, 2 seeds | − uniform at equal size | | | +0.26 | do not separate from an even cut | §300 |
| v10's own short fine-tune | sens − mild, as v10's reward sees it | +4.05 | | | VISIBLE: the lever was in v10's reward | §259 |

**The recovery** (details in Section 6).
- Keep the last epoch (§330), cosine from lr 0.1 (§251), CUDA graphs at batch 256 (G2): the same accuracy, several times faster. G2 became the one recovery (§324, §348).
- One cut replaced the walk: ONE-SHOT-EQUIVALENT for sens on DepGraph's ResNet-56 (−0.155 at 10k), at 19.0 to 19.7 minutes against 85.1 for DepGraph's pipeline (§309).

**Why v10 collapsed** (§331; a diagnostic of its training record, not a result).
- The action explained about 1 % of the per-step reward's variance.
- Sparing a sensitive layer paid off only many steps later, beyond the critic's horizon.
- On 8 October the action became a whole plan (§332).

**Concluded.**
- On thin ResNets, allocation is worth about a point over an even cut and two over mild, mostly by keeping residual streams whole.
- On standard-width networks the recovery absorbs it, or it is bought with FLOPs [inference from §279, §299, §305].
- The walk agent could not learn a lever its own reward could see.

### Phase 4, 9 to 14 October: the plan-as-action agent (glossary §6, second part)

**Question.** The agent proposes one whole plan per network: a keep fraction per coupled channel group, decoded to the exact budget. Eight plans per network and budget are scored against their shared mean (REINFORCE with a POMO-style baseline, no critic). Does it learn, and does it beat the best rule fixed in advance?

**What ran.**
- **T0** (one network) and **T1** (October's 10-network catalog agent).
- FLOPs-budget agents and the two priors.
- The pool of nine held-out networks:
  - CIFAR-10: the thin ResNet-56 ×4 and ×8, DepGraph's ResNet-56, chenyaofo's ResNet-56 (a public checkpoint collection), MobileNetV2 ×1.4, DenseNet-100 and VGG-16-BN;
  - CIFAR-100: the thin ResNet-20 ×8 and DepGraph's VGG-19.

The thin ResNet-20 ×8 on CIFAR-100 (72,000 parameters) is **the fragile network** below.

**The agent learns**, the first one that does:
- T0 − mild +2.35 (val +2.17, 10k +2.26) on its own network (§341);
- T1 − mild +2.20 (+2.20, +2.20) on a held-out one (§346).

Both read LEARNS, not BEATS-PRIOR (T0 − sens +0.11).

| Study | Result | Call | § |
|---|---|---|---|
| Training reward (D-PROXY) | the raw cut ranks plans like the 100-epoch recovery near the rules | VALID: reward = cut | §340 |
| Representation probe (D-IMIT) | the state imitates sens's plan at ρ +0.872 with the sensitivity columns, +0.446 to +0.586 without; a random encoder +0.841, the trained one +0.801 | SUFFICIENT | §344 |
| The params prior | the cost-aware rule (sens_cost: loss rise per unit of cost saved) − sens at equal params: +0.39 to +0.47 on three nets | adopted | §355 |
| The FLOPs prior | sens_cost − sens_F on the thin ResNet-56 at FLOPs 0.6: −0.33 | COST-HURTS: the prior is the floored FLOPs rule (sens_F) | §355, §357 |
| Pools at moderate budgets | agent − prior: FLOPs 0.6 −0.21 [−0.48, −0.00]; params 0.6 −0.01 [−0.21, +0.21]; params 0.45 +0.18 | AT-PRIOR-POOL | §366, §370, §373 |
| Headroom (val-picked alternatives to the prior) | −0.04 (FLOPs 0.6), +0.04 (FLOPs 0.45), +0.22 (params 0.6) | NO-HEADROOM | §367, §368, §372 |
| Deep params budgets | T1 at params 0.35: −0.42; T5-DEEP (T1's line trained on budgets from 25 %) at 0.25: −1.60, with −16.84 on the fragile network | BELOW-PRIOR-POOL | §374, §380 |
| Reward fidelity, params 0.35 | one-epoch fine-tune ρ +0.60 (ceiling +0.73); raw cut +0.41; BN-recalibrated +0.45; on the fragile network the cut and BN rank backwards (−0.84, −0.85) | one epoch VALID | §375 |

**Concluded.**
- The plan agent reaches the rules without passing them.
- At deep params budgets the cut reward ranks plans backwards on the fragile network.
- Rewards closer to recovery (batch-norm, then 32 SGD steps) repair it (§378, §383, §387).

### Phase 5, 15 October to 14 November: final tables, deep budgets, transfer, harder benchmarks, cost, room (glossary §7)

**Question.** At five seeds, with an exactly reproducible recovery, where do the agents stand against the rules: at literature points, on new architectures and datasets, below their training range, and in wall time? Is there room above the rule?

**What ran.** Ido set the agents of record on 17 October:
- **T6-fs** at equal params: a direct agent rewarded after 32 SGD steps, trained on budgets 25 to 85 %.
- **T4-F** at equal FLOPs: a correction to the FLOPs rule, bounded within e^±0.3 of its weights.

| Study | Result: TEST 5k (val, 10k) | Call | § |
|---|---|---|---|
| FINAL, T6-fs − cost-aware rule, 9 nets, 5 seeds | 60 / 45 / 35 / 25 % kept: +0.05 [−0.17, +0.30] / +0.29 [−0.08, +0.77] / +0.24 [+0.02, +0.53] / −0.22 [−1.52, +0.41] (val +0.16 / +0.23 / +0.36 / −0.22; 10k +0.10 / +0.26 / +0.30 / −0.22). The three-seed +0.42 at 45 % (§390) did not hold | AT-PRIOR-POOL ×4 | §406 |
| FINAL, T4-F − floored sens_F | 60 / 45 %: −0.16 [−0.49, +0.07] / −0.16 [−0.71, +0.17] (val −0.20 / −0.08; 10k −0.18 / −0.12) | AT-PRIOR-F-POOL ×2 | §405 |
| Ten CIFAR-10 literature points | level at nine; −0.30 at params 0.125 on DepGraph's ResNet-56 (Section 5) | AT ×9, BELOW ×1 | §408 |
| New architectures (WRN-16-4, WRN-28-2, PreAct-ResNet-20 and -56; C10 and C100) | params 0.45: −0.32 [−0.88, +0.14] (WRN-28-2 C100 −1.88); 0.25: −0.26 | BELOW; AT | §407 |
| Below the training range | params 0.15 / 0.10: −0.86 / −0.43 (fragile network −6.78 / −4.58); FLOPs 0.25 / 0.15 / 0.10: −0.09 / −0.23 / −0.30 | BELOW; AT; BELOW by a hair | §413, §416 |
| Controls | agent − random best-of-100 with its own reward: +0.51 [+0.16, +0.91], +0.45 [−0.61, +1.31]; L1 − random channels at the agent's widths: +0.13, +0.23 | AGENT-BEATS-SEARCH; RANK-SAME | §396, §398 |
| CIFAR-100 and Tiny-ImageNet published points (never trained on either) | level at 4 of 6; VGG-16-BN Tiny-ImageNet 0.48 +1.26, where the even cut beats both; ResNet-18 Tiny-ImageNet −0.74 | AT ×4, BEATS ×1, BELOW ×1 | §418 |
| ImageNet ResNet-50, one seed | agent − rule −0.08 [−0.34, +0.17] (val +0.17) at 2.08×, −0.16 [−0.41, +0.09] (val −0.34) at 1.79×; intervals over test images only | no call | §427, §428, §430 |
| Accuracy-limit mode (NEON's preference) | agent's size − rule's: −0.014 / −0.024 / −0.014 params kept | KAPPA-P SAME | §423 |
| Wall time, ResNet-56 C10, one RTX 4090 | 7.7 to 8.5 min per network (20.9 to 21.4 with a stock loader); eight published pipelines 44 min to 5.7 h; GNN-RL unfinished at 17 h | a measurement | §419 |
| Room above the prior | CIFAR-100 equal params +0.54 [−0.12, +1.38], on two networks. 30 C100 nets: room on 20 at equal FLOPs (+0.81 [+0.41, +1.25]; val +0.93, 10k +0.87); on 8 at equal params (+0.81; +0.76, +0.79) | ROOM on those networks | §434, §436, §437, §439 |
| Threshold rule (sens_thresh), same 30 nets | − FLOPs prior +0.56 (val +0.60); − params prior +0.24 (val +0.21) | reported | §439 |

The other ideas closed in this phase are in Sections 4.2 and 6.

**Concluded.**
- At five seeds the agents are level with the rules under both budgets on the pool, and at nine of ten literature points (one BELOW cell, at 8× params).
- They fall below the rule on new architectures at params 0.45, below the training range, and at one of six harder-dataset points.
- Efficiency is the clean advantage.
- Room above the rule exists network by network, mostly on CIFAR-100. That set up the transfer program.

### Phase 6, 15 to 17 November: the transfer program and the rule-blending agent (glossary §8)

**Question.** Trained broadly, does a frozen agent beat the rule on held-out networks chosen for room? Does it survive withholding families? Can blending the rules do better?

From here "T1" and "T2" name the transfer program's studies, not October's agents.

**What ran.**
- **T1 study.** A FLOPs agent (t1f) on 39 networks of nine families, and a params agent (t1p) on 45, read on 13 held-out CIFAR-100 networks drawn from the room screens: thin ResNet-20 and -56, ShuffleNetV2, VGG-BN, MobileNetV2, DenseNet-40, PreAct-ResNet-20, WRN-16-4. The call is at FLOPs 0.45, on 9 of them. Every agent-free rule runs beside every agent row.
- **T2 study.** Families withheld, one group per fold.
- **MENU.** The rule-blending agent m1f. It blends four rules (the FLOPs rule, the even cut, the cost-aware rule and the threshold rule) per network, then adds the bounded correction.

| Contrast (FLOPs 0.45, 9 networks, 3 seeds) | TEST 5k [95 % CI] | val | 10k | Call | § |
|---|---|---|---|---|---|
| t1f − floored sens_F (the FLOPs prior) | −0.17 [−0.73, +0.39] | −0.16 | −0.16 | LEVEL (p 0.82) | §440 |
| Threshold rule − floored sens_F (all 13 networks) | +0.64 [+0.26, +1.06] | +0.90 | +0.77 | reported (11 of 13 above) | §440 |
| t1f − threshold rule | −0.89 [−1.32, −0.48] | −1.06 | −0.98 | reported | §440 |
| m1f − floored sens_F | +0.73 [+0.22, +1.23] | +0.85 | +0.79 | LEVEL (p 0.039, Holm 0.078) | §441 |
| m1f − threshold rule | +0.00 [−0.32, +0.44] | −0.06 | −0.03 | LEVEL | §441 |
| m1f − best of four (per-network val pick among the four rules) | −0.15 [−0.45, +0.15] | −0.22 | −0.19 | reported | §441 |
| T2 agent (family withheld) − floored sens_F | −0.52 [−0.98, −0.10] | −0.32 | −0.42 | FAMILY-LEVEL | §445 |
| T2 agent − t1f | −0.35 [−0.55, −0.13] | −0.16 | −0.26 | NOT NON-INFERIOR (margin −0.3) | §445 |

**Notes.**
- m1f puts 0.67 to 0.84 of its blend on the threshold rule, by family, not by network.
- It keeps 0.436 of the params, against the prior's 0.387.
- t1p has no ledger section. T2's params folds never started.

**Concluded.**
- The bounded correction keeps its agent at the rule [inference: by design].
- The blend reaches the strongest rule by choosing it [inference, from its shares].
- Withholding a family costs about a third of a point.

### Phase 7, 18 to 20 November: a wider menu, a per-network pick, distillation, the sealed set (glossary §9)

**Question.** Can the blend's ceiling be raised, and how do we keep a clean final test?

**What ran.** Three validation-only screens (ENV, PICK, KD), the final agent's catalog screen, and the sealed set's published points.

| Study (FLOPs 0.45 and 0.20, the 9 networks) | Result | Call | § |
|---|---|---|---|
| ENV: LAMP and a global magnitude ranking (our one-shot structured adaptations) as extra rules | val-best on 4 of 9 at 0.45 (+0.18 val), none at 0.20; LAMP collapses on residual networks | pursued on the count, narrowly | §442 |
| PICK: a one-epoch val check chooses among the blend and six rules | +0.25 [+0.07, +0.43] at 0.45 (val +0.15, 10k +0.20); −1.95 at 0.20, one recovery never trained | DROP | §443 |
| KD: distillation from the unpruned network during recovery | −0.16 [−0.96, +0.56] at 0.45 (val +0.00, 10k −0.08); −0.91 at 0.20 (−0.50, −0.70); thin ResNets lose, MobileNetV2 gains | DROP | §444 |
| REC-SW: the final agent's training families screened | 49 of 50 networks enter | entry | §446 |
| LIT-SEAL: published points checked at the source | DepGraph publishes no parameter counts; 18 of 38 sealed networks have a point | | §447 |

**The sealed set (SW, Ido, 18 to 19 Nov).**
- The final agent (FINAL-SW) trains only on families no published CIFAR pruning table tests: MobileNetV1, SqueezeNet, EfficientNet, MobileNetV3, HarDNet, DLA and ConvNeXt (49 networks).
- It was frozen on 20 November with checksums.
- It is read once on 38 fresh checkpoints of the literature's own families (queue row SEALED, held; Section 7).

**Concluded.**
- At 0.45 the choice among these plans is nearly used up.
- A chooser that saw each plan's validation accuracy after the full recovery would add only +0.05 [−0.21, +0.38] (val +0.51, 10k +0.28) beyond the one-epoch pick (§443).

### Phase 8, 20 to 25 November: the recalibrated rule, DepGraph's own code, Gilad's ideas, the final agent (glossary §10)

**Question.** Is there a better rule measurement? Is the gap to DepGraph allocation or recovery? Can cheap or early signals stand in for recovery (Gilad's NAP2 idea, 23 Nov)? Should the size be chosen per network (Gilad's equilibrium, 23 Nov)? Where does the final agent stand?

**What ran.** A recalibrated rule (RAR) and the agents against it; the rule inside DepGraph's code (P6 to P9); first tests of Gilad's ideas; the final agent's first read (FIN-RAR).

| Study | Result | Call | § |
|---|---|---|---|
| RAR: the threshold rule with batch-norm statistics re-estimated (8 batches) before each sensitivity probe | equal FLOPs: +0.46 [+0.02, +0.90] over the threshold rule, keeping 17 to 32 % more params; equal params: −0.93 [−1.33, −0.54] (val −0.87, 10k −0.90) | RAR-GO; RARP-BEHIND (a params-for-FLOPs trade) | §448, §451 |
| m1f − rarF (RAR at FLOPs 0.20 and 0.45) | −0.88 [−1.47, −0.27] (−1.22, −1.05); given rarF's measurement +0.02 [−0.32, +0.40] (−0.24, −0.11), playing the threshold rule in 72 % of plans | AGENT-BEHIND; then AGENT-LEVEL | §449, §463 |
| Final agent, with the measurement − rarF | −0.52 [−1.08, +0.18] (−0.85, −0.68); −1.14 at FLOPs 0.20; the threshold rule in 7 % of plans | FIN-BEHIND | §464 |
| The rule's widths inside DepGraph's own code, after its sparsity training | against DepGraph's full method, 10k −0.03 (VGG-19 C100, 8.84×) and +0.21 (ResNet-56, 2.11×); without sparsity training the rule's widths beat DepGraph's own widths by +0.47 | P7, P8, P9 LEVEL; P6 (no sparsity training) BEHIND DepGraph's full method | §450, §453 |
| Published widths through our cut and recovery | within 0.32 of every arm at 2.1× to 3× (one seed); at about 9× on VGG-19 the unlocked threshold rule is +0.67 and +0.75 above the published plan | reported | §456 |
| SIM: pick plans by a 2-epoch recovery | +0.42 [+0.06, +0.87] at equal FLOPs (+0.49, +0.45); +0.00 [−0.18, +0.16] held to the rule's size | SIM-GO, size bought | §452 |
| PRED-REC (Gilad's NAP2 idea): predict the recovered result at cut time | Kendall τ +0.081 [+0.034, +0.132]; the cut alone +0.156; a 2-epoch probe +0.518; a replicate run +0.545 | PREDICT-NO | §454 |
| TRACE: how early does the probe's val rank plans? | after 125 of 392 steps τ +0.483 (full probe +0.518); trajectory features −0.120 [−0.180, −0.060] | SHORT-GO; TRAJ-NOT | §461 |
| EQUIL, EQUIL-2, EQUIL-3 (Gilad's equilibrium): utility = accuracy plus a price on size | a per-network size gains +0.01 [−0.03, +0.04] at middle prices; read from the cut it loses 2.3 to 7.8 utility under every form; the linear form chosen on fixed grids, the per-halving form on calibrated grids (on a tie) | EQ-SMALL; RECOMMEND A, then B | §455, §457, §459 |
| SIZE-PROBE; C3-SPLIT | a short recovery cannot choose the size; a probe pick at equal size gains +0.06 [−0.29, +0.40] | NO-GO; C3-STOP | §462, §460 |
| SHORT-IMN | 3- and 9-epoch ImageNet recoveries land 4.06 and 2.41 below 90 epochs | FAR | §458 |

Not ledgered, read in their queue rows:
- **STAGED** (21 Nov): staging the rule's cut with short fine-tunes is not the winner: staged − one-shot TEST 5k −0.34 (val +0.51, 10k +0.08).
- **P4** (22 Nov): a surrogate fitted to recorded outcomes does not rank or select plans.
- **UNTRAINED** (21 Nov): the untrained agent's allocation equals the prior's; its cut differs by rounding.

**Concluded.**
- rarF is the strongest same-pipeline rule at equal FLOPs.
- The blend's gap to it was the measurement, not the policy.
- The final agent trails rarF at the deep cut.
- Nothing measured before or early in recovery beats a short recovery's own validation read.

### Phase 9, 25 to 30 November: the room that is left, the reward ladder, the learner, a recovery-aligned retrain (glossary §11)

**Question.** Where is room left above the strongest rule? Can a short recovery or a learned judge find it? Is the learner the bottleneck?

**What ran.** Room and learnability screens, a size head (SZH), AMC's search, a reward ladder, the NAP2-v2-style judge (NAPJ), a same-network search (SAMENET) and CPU audits of the learner.

| Study | Result | Call | § |
|---|---|---|---|
| SHORT-ROOM: if the product is a 2-epoch recovery, a 2-epoch val pick − threshold rule | +3.97 [+2.04, +6.48] (val +4.18, 10k +4.08) | SHORT-PICK, a screen | §465 |
| SHORT-LEARN: features fitted leave-family-out pick the plan | −5.63 [−8.61, −3.03] (−5.69, −5.66) | LEARN-NO | §467 |
| SZH-1, SZH-2: choosing each network's FLOPs size | room +1.85 [+1.10, +3.09] utility; a learned head − the nearest training network's size −0.59 [−1.16, −0.03] (−0.58, −0.59) | STAGE2-GO; HEAD-NO | §466, §468 |
| AMC's own DDPG search inside our pipeline | the final agent above it by +0.97 [−0.02, +2.03] at 0.45 and +6.60 [+3.11, +10.74] at 0.20; the threshold rule by +0.69 and +5.84 | reported | §469 |
| PR: threshold rule − FLOPs prior on 26 CIFAR-10 networks | val +0.24 [+0.04, +0.47], p 0.085 (TEST +0.22, 10k +0.23) | LEVEL: the prior stays | §470 |
| STEP0: best of four agent-free plans − threshold rule | +0.19 [+0.06, +0.35] (+0.25, +0.22); +0.60 at FLOPs 0.20 on CIFAR-100 | ROOM | §471 |
| LADDER, LADDER-20: a 10- or 20-epoch recovery as judge at equal size | −0.035 [−0.376, +0.306]; +0.320 [+0.113, +0.550] (+0.395, +0.357), +0.29 of it from choosing among the rule's own runs | NO; GO | §472, §474 |
| NAPJ: our implementation of NAP2-v2-style early-training features (11,668 read during a 2-epoch recovery) as a judge | τ +0.490 against +0.518 for the probe's val read (−0.028 [−0.085, +0.024]); its pick − rule +0.027 [−0.324, +0.367] | NAP-NOT, PICK-NO | §476, §477 |
| SAMENET (Ido's side idea): a policy-gradient search on the target network itself | +0.469 [+0.031, +0.895] over one rule run; +0.005 [−0.443, +0.444] over the rule's best of 24 | PG-BEATS-RULE; PG-IS-SELECTION | §480 |
| The learner on a planted reward (CPU, synthetic reward, never a result) | every update clipped; the blend's rule set by the seed; with fixes 64 to 76 % of the planted room against a 75 % bar; search-then-copy and copying best plans no better | LONG-SHORT, EXIT-NO, IMIT-NO | §473, §475, §478, §479 |

The final agent's retrain (C2-RT: rarF's measurement, the upgraded learner, a reward read after a 125-step recovery) was registered on 28 Nov and is read in Phase 10.

**Concluded.**
- After a full recovery the remaining room is small, and mostly selection among measured plans.
- The learned judges, the size head and the learner changes did not take it.

### Phase 10, 1 to 4 December: removing whole blocks

**Question.** The levers that only narrow layers were exhausted. Does removing whole residual blocks, then letting the strongest rule narrow the rest, beat rarF? Can a frozen agent learn when to do it?

**What ran.** The last width-only retrains, a room analysis, depth studies ending in a confirmation on unseen networks (DCONF), a speed test (DRUN), a learner study (WREG) and depth at Table 1's points (DLIT).

**Width-only lines, closed** (FLOPs 0.20 and 0.45, the 9 held-out CIFAR-100 networks):

| Study | Contrast | TEST 5k [95 % CI] | val | 10k | Call | § |
|---|---|---|---|---|---|---|
| C2-PR: the final agent retrained with the 125-step reward | − rarF | −1.819 [−4.228, −0.135] | −2.158 | −1.988 | C2-BEHIND | §481 |
| The same | − the retrain with the cut reward (C2-CUT) | −1.160 [−3.838, +0.630] | −1.150 | −1.155 | PR-HURTS; one VGG-16-BN recovery never left chance, and it recovers under 1 of 3 seeds (§482) | §481 |
| DPK: C2-CUT's recipe on T1's 39 networks | − rarF | −0.327 [−0.810, +0.165] | −0.592 | −0.460 | BEHIND, on the mean alone | §483 |
| UNI: the blend trained on 88 networks | − rarF | −0.117 [−0.333, +0.101] | −0.384 | −0.251 | LEVEL; rarF's own rule in 99.8 % of plans | §485 |
| TWO-B: a FLOPs and a params budget at once | agent − the rule tilted by the same second knob | −0.145 [−0.434, +0.225] | −0.107 | −0.126 | AGENT-LEVEL | §487 |
| FAMROOM: 26 C10 + 26 C100 networks, four rules | per-network choice − the best rule on the family's other networks | +0.20 [+0.06, +0.36] | +0.23 | +0.22 | NO-ROOM | §488 |

**Depth:**

| Study | Contrast | TEST 5k [95 % CI] | val | 10k | Call | § |
|---|---|---|---|---|---|---|
| DEPTH: half the FLOPs cut as whole blocks (lesion order), then rarF; FLOPs 0.20 | − rarF | −0.017 [−1.608, +2.018] | +0.272 | +0.128 | DEPTH-LEVEL as one share; a per-network choice has room (+1.083 [+0.451, +1.725]) | §484 |
| DEPTH-AG: a frozen agent picks the share (none, 0.25, 0.50), 6 networks | − rarF | +0.845 [−0.420, +2.604] | +1.121 | +0.983 | LEVEL (one network carries it) | §486 |
| The same | − a block-type rule from the same data | −0.044 [−0.132, +0.000] | −0.052 | −0.048 | RULE-SELECTION: same choice on 11 of 12 groups | §486 |
| DGATE: a gate on the accuracy right after the cut | − the block-type rule | −0.468 [−0.949, −0.058] | | | LEVEL: no signal | §489 |
| WBLK: which blocks go | shallowest first − lesion order | +1.029 [+0.393, +1.720] | +0.569 | +0.799 | NO-ROOM per network; deepest first −6.678 | §490 |
| COMBO: a family rule over every measured option, 10 networks | − rarF | +1.071 [+0.320, +2.013] | +1.112 | +1.091 | RULE-WIN; all of it is depth | §491 |
| **DCONF: the depth rule (DRULE)**: identity-residual networks lose half the FLOPs cut as whole blocks, shallowest first; rarF alone elsewhere | − rarF, 12 networks never used | **+1.020 [+0.242, +1.908]** | +0.880 | +0.950 | AHEAD | §492 |
| **DCONF: the frozen depth-aware agent (DAG-S)**, trained on 26 other networks | − rarF | **+0.994 [+0.252, +1.832]** | +0.856 | +0.925 | AHEAD | §492 |
| DCONF | DAG-S − DRULE | −0.026 [−0.153, +0.106] | −0.023 | −0.025 | RULE-SELECTION | §492 |
| DRUN: GPU speed at equal FLOPs (RTX 4090, fp32, eager PyTorch, 22 groups of 11 small CIFAR networks) | depth's speed-up over the original ÷ rarF's | 1.267× [1.192, 1.339] at batch 256; 1.327× [1.290, 1.364] at batch 1 | | | FASTER, FASTER | §493 |
| WREG: the learner on a planted reward (diagnostic) | noise-free runs; a weighted-regression update | 0.02 to 0.03 closer without noise; weighted regression ends 1.35× and 1.36× further | | | BOTH (residual line), CAPACITY-BOUND (blending line); WREG-WORSE; closed | §494 |
| DLIT (4 Dec): depth at Table 1's own cells | depth − Table 1's rule, 5 seeds | −0.43, −1.74, −1.70 on DepGraph's ResNet-56; −0.07, −0.37 on ResNet-110 (Section 5.3) | | | DEPTH-BEHIND ×4, LEVEL ×1 | §495 |
| FILT (4 Dec): which filters are cut, at the strongest rule's widths (six networks never used, FLOPs 0.20 and 0.45, two seeds) | the best of L1, L2, FPGM, BN scale and random per network, picked on val, − L1; beside, random − L1 | +0.16 [+0.02, +0.33]; random −0.68 [−1.29, −0.12] | random −0.59 | random −0.63 | OPEN; CHOICE-MATTERS (beside) | §496 |
| LATADD (4 Dec): per-layer latency tables against measured GPU latency (six networks, 32 pruned versions each, RTX 4090) | share of equal-FLOPs pairs put in the wrong speed order | table 0–7 % in 11 of 12 cells; FLOPs 42–67 % | | | MIXED (timing, no accuracy) | §497 |
| FSHORT (4 Dec): which filters are cut, with the final fine-tune cut to 1 or 5 epochs (same networks and widths, one seed) | best known criterion per network, picked on val, − L1 | +5.91 [+3.95, +8.25] (1 epoch); +0.63 [+0.43, +0.82] (5 epochs; FPGM alone +0.57 [+0.33, +0.81]) | FPGM +1.74 / +0.32 | FPGM +1.80 / +0.45 | FILTER-ROOM at both | §499 |
| FSEL (4 Dec): selectors that read data (Taylor scores on training batches; the measured loss rise when one channel is removed), same cells as FSHORT | selector − FPGM, 5 epochs | Taylor −2.19 [−3.04, −1.34]; measured −1.67 [−2.80, −0.64]; FPGM − L1 at a second seed +0.51 [−0.05, +1.28] | −1.58 / −1.78 | −1.88 / −1.72 | SELECTOR-BEHIND ×2; R OPEN | §500 |
| RSEL (4 Dec): a selector that reads data and models redundancy (greedy removal of the channel the others predict best, on the activations the next layer reads) | redundancy − FPGM, 5 epochs, seeds 47 and 48 | −1.62 [−3.14, −0.46]; FPGM − L1 pooled over both seeds +0.54 [+0.19, +1.01] | −1.66 | −1.64 | SELECTOR-BEHIND | §501 |
| WCOND (4 Dec): depth only where the first stage has at most 10 channels, 24 thin-res-net networks never used | depth − rule, seed 47 | no call (the rule cannot reach FLOPs 0.20 on 3-channel networks); beside +1.37 [+0.46, +2.41] at widths 3–9, +0.24 [−0.16, +0.67] at 11–15 | +1.53 / +0.15 | +1.45 / +0.19 | NO CALL | §498 |

**Where the depth gain sits.**
- **By budget** (§492): +1.77 [+0.50, +3.24] at FLOPs 0.20; +0.27 at 0.45, with an interval that crosses zero.
- **By network** (§492, DRULE − rarF):
  - largest on the narrowest ResNets: ResNet-56 ×5 C100 +4.02, ResNet-20 ×5 C100 +3.42, ResNet-56 ×4 C10 +2.84;
  - below: ResNet-20 ×12 C10 −0.72, ResNet-32 C100 (16 channels) −0.42, ResNet-56 ×14 C100 −0.21.
- **Families resampled too** (§492): DRULE +1.020 [−0.084, +1.839], LEVEL by the thresholds; DAG-S +0.994 [+0.014, +1.800].
- **Scope** (§492): every held-out network is a new width or depth of a training family.
- **On the agent's 18 residual training networks** (one seed each; read beside in §495, no call):
  - thin (4 to 10 channels): +2.97 at FLOPs 0.20 and +0.78 at 0.45, positive on 7 of 7;
  - standard width (16 channels): −1.14 and −0.21, positive on 3 of 10.
- **At Table 1's 16-channel points**: depth is behind at four of five (DLIT).

**Concluded.**
- Depth is the first change that puts both a fixed rule and a frozen agent above the strongest single width rule on networks never used, and its networks run faster.
- The agent learned the rule and did not beat it.
- The gain is a thin-network effect that reverses on the literature's standard-width ResNets.
- [inference, not tested] In a thin network each further channel removed costs a lot, so dropping a block is cheaper; with 16 channels narrowing is cheap.

## 4. Every agent and every rule against its comparator

```mermaid
flowchart LR
    W["Walk agents up to v10<br/>Aug to 9 Oct<br/>all collapsed to keep 90 percent"] --> P["Plan agents T0, T1<br/>9 Oct, learn"]
    P --> D["Direct params agents<br/>T5-bn, T6-bn, T6-fs<br/>T6-fs of record"]
    P --> R["FLOPs residual agents<br/>T2-F, T3-F, T4-F<br/>T4-F of record"]
    R --> B["Broad catalog residual t1f<br/>15 Nov"]
    R --> M["Rule-blending agent m1f<br/>17 Nov"]
    M --> F["Final agent FINAL-SW<br/>frozen 20 Nov"]
    F --> C["Retrains C2-PR, C2-CUT, DPK<br/>28 Nov to 2 Dec"]
    M --> U["UNI on 88 networks<br/>2 Dec"]
    M --> G["Depth-aware agents<br/>DEPTH-AG, DAG-S, 2 to 3 Dec"]
```

**Status**: adopted (of record, or used by every later row); superseded (replaced by a later version); rejected (failed its call or not promoted); test (measures transfer, not a candidate); open (current). All rows are PRELIM.

### 4.1 Walk agents (legacy protocol before 29 September)

| Agent (codename) | Dates | What it is | Headline contrast | Call | § | Status |
|---|---|---|---|---|---|---|
| First frozen walk agent (the 10-network actor) | Aug | NEON's walk on CNNs: A2C, tolerance reward, τ 10 | inside τ on easy families; thin ResNet-56 ×4 −15.9 / −16.2 / −17.2 at 0.70 params | missed τ on the hard net | §3 to §6, §54 | superseded |
| v2 (v2a, v2b, v2c) | mid-Sep | first PPO campaign | v2a 1.0 kinder than mild at keep 0.923 | under the 2-point bar | §77 to §92 | rejected |
| v3; V4 | Sep | ranking menu; rate and ranking as two decisions | mild copies around keep 0.92; V4 −6.9 at keep 0.923 | | §95, §102, §107 | rejected |
| V6 | Sep | in-band linear reward | the 0.9 rate at every free decision | | §111, §123, §339 | rejected |
| V7 trains | late Sep | area probe; factored retry; budget-priced action with STOP; group tokens | STOP train saved no snapshot | | §134 to §137 | rejected |
| Stage-4; C2 NEON-raw | from 29 Sep | walk agents under the clean protocol; the second with NEON's raw reward | never beat mild by the 1-point bar (M1) | M1-neg | §193, §198, §202, §218 | rejected |
| v10 | early Oct, stopped 10 Oct | fixed-target reward toward a sampled size | v10 − mild −0.18 at κ 0.6 (0.9 rate only) | FLAT | §248, §331 | rejected; replaced by the plan agent (§332) |

### 4.2 Plan agents (from 9 October)

| Agent (codename) | Dates | What it is | Headline contrast: TEST 5k (val, 10k) | Call | § | Status |
|---|---|---|---|---|---|---|
| T0; T0-bn | 9 Oct | plan agent on one thin ResNet-56, raw-cut reward; T0-bn with a BN-recalibrated reward | − mild +2.35 (+2.17, +2.26); − sens +0.11; T0-bn − T0 −0.47 | LEARNS | §341 | superseded |
| T1 (October); T1-C | 9 to 10 Oct | 10-network catalog, params budgets; T1-C adds 8 CIFAR-100 nets | − mild +2.20 (+2.20, +2.20); − even cut on DepGraph's ResNet-56 +0.96 (+0.54, +0.75); pools −0.01, +0.18, −0.42 at 0.6, 0.45, 0.35; T1-C − T1 +0.02 | LEARNS; AT, AT, BELOW; POOL-NEUTRAL | §346, §356, §370, §373, §374 | superseded |
| LOFO-R; LOFO-V | 10 Oct | trained with no ResNet; with no VGG | no-ResNet fold on DepGraph's ResNet-56 +0.95 over the even cut; no-VGG fold −0.33 on VGG-16 | HOLDS; FAILS-CLEAN | §354, §358, §363 | test |
| T0-F; T0-F2 | 10 Oct | plan agent under a FLOPs budget; then with the width floor | T0-F − mild_F (mild walked to a FLOPs target) −0.42; T0-F2 − mild_F +0.51, − sens_F −0.57 | FAILS-CONTROL; LEARNS by 0.01 | §350, §357 | superseded |
| TM | 10 Oct | one agent for both budget types | − T1 −0.52; − mild_F −0.66 | FAILS | §360 | rejected |
| T2-F; T3-F (October) | 10 to 11 Oct | correction to sens_F; plus advantage normalisation | − floored sens_F −1.89; −1.54 | BELOW-PRIOR | §361, §364 | rejected |
| **T4-F** | 11 Oct; of record 17 Oct | correction bounded within e^±0.3 of the FLOPs rule | − T3-F +1.07; FINAL − prior −0.16 [−0.49, +0.07] (−0.20, −0.18) and −0.16 [−0.71, +0.17] (−0.08, −0.12) | BOUND-HELPS; AT-PRIOR-F-POOL | §365, §405 | adopted (FLOPs agent of record) |
| T5-floor; T5-DEEP | 13 Oct | training keep floor 0.25; budgets from 25 % | − prior at 0.35 −0.35; −0.46 (T5-DEEP at 0.25 −1.60) | BELOW-PRIOR-POOL | §376, §377, §380 | rejected |
| T5-bn | 13 Oct | T1's line with the bn8 reward | − T1 +0.45; − prior at params 0.38 on DepGraph's ResNet-56 +0.35 (+0.02, +0.19) | LEARNS-MORE; BEATS-PRIOR, TEST half only | §378, §382 | superseded |
| T6-bn; ENS-T6BN | 14 to 15 Oct | bn8 reward on budgets from 25 %; three seeds' scores averaged | − prior +0.02 / +0.30 / +0.19 / −0.17 at 0.6 to 0.25; ensemble −0.28 (fragile net −3.61) | AT ×4; AT, SAME | §383, §384, §386 | superseded; rejected |
| **T6-fs** | 14 to 15 Oct; of record 17 Oct | 32-SGD-step reward on budgets from 25 % | FINAL − cost-aware rule +0.05 / +0.29 / +0.24 / −0.22 (val +0.16 / +0.23 / +0.36 / −0.22; 10k +0.10 / +0.26 / +0.30 / −0.22) | AT-PRIOR-POOL ×4 | §387, §390, §406 | adopted (params agent of record) |
| T7-C; T8-fs | 15 to 17 Oct | T6-bn and T6-fs lines with CIFAR-100 in the catalog | T7-C − T6-bn +0.5163 at 0.25; T8-fs − T6-fs −0.57 at 0.25 | CATALOG-HELPS; CATALOG-HURTS | §389, §400 | rejected |
| D5, D5X (ft1w) | late Oct | one-epoch reward, warm-started on budgets 10 to 50 % | three-seed beats at 35 / 25 / 15 % turn level at five seeds; below on new networks at 15 % | promotion rule did not fire | §414, §417 | rejected |
| D9; T9-fs; ENC; M12 | 21 Oct to 6 Nov | fewer networks; budgets from 10 %; other encoders | 3 to 5 nets match 10 at 45 %; deeper range −0.33 to −0.55; larger encoder ties; rule-inputs model worse on new nets at 15 % | RANGE-HURTS; not promoted | §415, §421, §422, §426 | rejected |
| HOLDOUT (hof: FLOPs agent; hop: params agent); HOC (hop on CIFAR-100 only) | 29 Oct to 9 Nov | no CIFAR-10, no plain ResNet, no VGG in training | FLOPs agent − T4-F −0.04 (−0.13, −0.09); params agent − T6-fs −0.51 / −0.70; CIFAR-100 only −0.91 / −1.55 | SAME; WORSE; DROP-HURTS | §420, §429 | test |
| FB (validation fallback) | 19 Oct to 9 Nov | the agent's plan unless a one-epoch val check prefers the rule's | fragile net +0.58 against the rule at 25 %; new architectures +0.09 / +0.08 | TAIL-REMOVED; AT | §409, §410, §431 | adopted as a labelled variant, never the agent's row |
| t1f; t1p (T1 study) | 15 to 18 Nov | correction agent on 39 networks; params agent on 45 | t1f − prior −0.17 [−0.73, +0.39] (−0.16, −0.16); t1p not ledgered | LEVEL | §440; queue row T1 | superseded; open |
| T2 folds (T2 study) | 15 to 20 Nov | families withheld | − prior −0.52 [−0.98, −0.10]; − t1f −0.35 [−0.55, −0.13] | FAMILY-LEVEL; NOT NON-INFERIOR | §445 | test |
| m1f (MENU) | 17 to 18 Nov | four rules blended, then the bounded correction | − prior +0.73 [+0.22, +1.23] (+0.85, +0.79); − threshold rule +0.00; with rarF's measurement − rarF +0.02 | LEVEL; AGENT-LEVEL | §441, §449, §463 | superseded |
| Final agent (FINAL-SW) | frozen 20 Nov | m1f's line on SW's 49 networks | with the measurement − rarF −0.52 [−1.08, +0.18] (−0.85, −0.68) | FIN-BEHIND | §464 | open (sealed read held) |
| Size head (SZH-2) | 25 Nov | a ridge head picks each network's FLOPs size | − nearest-network rule −0.59 [−1.16, −0.03] (−0.58, −0.59) | HEAD-NO | §468 | rejected |
| SAMENET | 26 to 28 Nov | a policy-gradient search per network | − the rule's best of 24 +0.005 [−0.443, +0.444] | PG-IS-SELECTION | §480 | rejected |
| C2-PR; C2-CUT | 28 Nov to 1 Dec | the final agent retrained with rarF's measurement; 125-step reward; cut reward | − rarF −1.819 [−4.228, −0.135] (−2.158, −1.988); −0.659 [−1.115, −0.263] | C2-BEHIND; PR-HURTS | §481, §482 | rejected |
| DPK; UNI | 1 to 2 Dec | C2-CUT's recipe on T1's catalog; m1f's line on 88 networks | − rarF −0.327 [−0.810, +0.165] (−0.592, −0.460); −0.117 [−0.333, +0.101] (−0.384, −0.251) | BEHIND (mean only); LEVEL | §483, §485 | rejected (width-only ceiling) |
| DEPTH-AG | 2 Dec | a frozen agent picks the depth share | − rarF +0.845 [−0.420, +2.604] (+1.121, +0.983); − block-type rule −0.044 | LEVEL; RULE-SELECTION | §486 | superseded |
| **DAG-S** | 3 Dec | depth-aware agent, shallowest blocks first | − rarF +0.994 [+0.252, +1.832] (+0.856, +0.925); − DRULE −0.026 [−0.153, +0.106] | AHEAD; RULE-SELECTION | §492 | open (current proof of concept) |

### 4.3 Rules and other comparators

| Rule (codename) | Dates | What it is | Headline contrast: TEST 5k (val, 10k) | Call | § | Status |
|---|---|---|---|---|---|---|
| Mild heuristic (mild; mild_F) | Aug to Oct | keep 90 % of each group per walk step | sens − mild +2.08 on the thin ResNet-56, five seeds | | §321 | superseded (the LEARNS bar) |
| Even cut (uniform) | throughout | the same keep fraction everywhere | the allocation-free baseline | | | adopted (comparator) |
| Sensitivity rule (sens) | Oct | keeps tilted by each group's half-cut loss rise (PFEC) | − even cut on the thin ResNet-56 +0.96 (+1.10, +1.03); DepGraph's ResNet-56 0.00 | SURVIVES; ABSORBED | §299, §307 | superseded by sens_F and sens_cost |
| Keep-streams rule (inner) | Oct | residual streams whole, the rest even | sens − inner −0.34 (10k +0.03); worst arm on MobileNetV2 | STRUCTURAL | §271, §303, §321 | reported |
| **Cost-aware rule (sens_cost)** | 10 Oct | loss rise per unit of cost saved | − sens at equal params +0.39 to +0.47 | COST-HURTS at equal FLOPs | §355 | adopted (params prior) |
| **Floored FLOPs rule (sens_F)** | 10 Oct | sens on a FLOPs target with the two-channel floor | the FLOPs prior | | §357, §366 | adopted (FLOPs prior) |
| Multi-rate measurements (sca, scv, scq) | 29 Oct to 4 Nov | sca re-measures each group at its planned depth; scv uses damage curves with one multiplier; scq probes once at √κ | − sens_cost: sca −0.56 / −1.10; scv −3.60 / −2.93; scq −0.54 at 15 % | BELOW-RULE | §424 | rejected |
| Threshold rule (sens_thresh) | 29 Oct on | one global threshold on per-group damage curves (Li et al. 2017, as NNI and PaddleSlim run it) | − FLOPs prior +0.64 [+0.26, +1.06] (+0.90, +0.77) on 13 C100 nets; +0.22 (+0.24, +0.23) on 26 C10 nets | reported; LEVEL on C10 | §439, §440, §470 | reported beside every agent row |
| **Recalibrated threshold rule (RAR; rarF at FLOPs points)** | 22 Nov | BN re-estimated before each probe | − threshold rule +0.46 [+0.02, +0.90] at equal FLOPs (17 to 32 % more params); −0.93 [−1.33, −0.54] (−0.87, −0.90) at equal params | RAR-GO; RARP-BEHIND | §448, §451 | adopted (comparator for §463 to §492) |
| LAMP; global magnitude | 18 to 19 Nov | our one-shot structured adaptations | − prior at FLOPs 0.20: LAMP −7.57, global −4.43 | screen | §442 | rejected |
| Best of four (B4) | Nov | per-network val pick among four rules | m1f − B4 −0.15 | envelope | §441 | reported (not a rule) |
| Random best-of-100 (Li et al. 2022); AMC (He et al. 2018) | 16 Oct; 21 to 26 Nov | per-network searches, in our pipeline | agent − random search +0.51 / +0.45; threshold rule − AMC +0.69 / +5.84 | AGENT-BEATS-SEARCH; reported | §396, §469 | comparators |
| Rule's best of K (RULE-K) | 28 Nov | the rule run K times, best by 20-epoch val | equals SAMENET's pick (+0.464 over one run) | | §480 | comparator |
| Published widths (TP, TP0) | 21 Nov | the methods' own widths in our cut and recovery | within 0.32 at 2.1× to 3× | reported | §456 | comparator |
| Two-knob rule (TWO-B) | 2 to 3 Dec | rarF tilted to a FLOPs and a params target | both arms −1.8 against FLOPs-only plans at about 0.75× params | | §487 | adopted as a tool |
| Depth share, lesion order (DEPTH); block-type rule (RF-A); combined family rule | 1 to 3 Dec | blocks then rarF; share by block type; per-family best option | DEPTH − rarF −0.017; family rule − rarF +1.071 [+0.320, +2.013] (+1.112, +1.091) | DEPTH-LEVEL; RULE-WIN | §484, §486, §491 | superseded by DRULE |
| **Depth rule (DRULE)** | 3 Dec | identity-residual nets: half the FLOPs cut as whole blocks, shallowest first; rarF elsewhere | − rarF +1.020 [+0.242, +1.908] (+0.880, +0.950) on 12 unseen nets; behind at 4 of 5 Table 1 points | AHEAD; DEPTH-BEHIND ×4 | §492; queue row DLIT | open (needs a width condition) |

## 5. The literature head-to-head

### 5.1 Table 1 of the draft (§408), with the 4 December depth column

Final TEST 5k accuracy (%), mean ± SD over seeds 42 to 46; one cut and G2 for every arm.
- **Agent**: T6-fs at params points, T4-F at FLOPs points.
- **Prior**: the cost-aware rule at params points, the floored FLOPs rule at FLOPs points.
- **Last column**: the depth rule minus the prior (§495). VGG-16 has no residual blocks, so there the depth rule is the prior. The depth share is defined on FLOPs, so it did not run at params points.

PRELIM.

| Point | Origin | Agent | Prior | Even cut | Agent − prior (val / 10k / honest) | Call | Prior − even cut | Depth − prior (4 Dec) |
|---|---|---|---|---|---|---|---|---|
| DepGraph ResNet-56, params 0.38 (2.6×) | 93.36 | 93.72 ± 0.16 | 93.64 ± 0.25 | 93.04 ± 0.17 | +0.08 (+0.06 / +0.07 / −0.04) | AT-PRIOR | +0.60 | not run |
| DepGraph ResNet-56, FLOPs 0.39 (2.57×) | 93.36 | 93.38 ± 0.23 | 93.24 ± 0.24 | 92.70 ± 0.21 | +0.15 (+0.11 / +0.13 / +0.21) | AT-PRIOR | +0.53 | −0.43 |
| VGG-16 C10, FLOPs 0.465 (HRank's point) | 93.74 | 93.92 ± 0.17 | 93.88 ± 0.40 | 93.56 ± 0.19 | +0.04 (−0.07 / −0.01 / −0.12) | AT-PRIOR | +0.32 | = prior |
| VGG-16 C10, FLOPs 0.34 (CHIP's point) | 93.74 | 93.23 ± 0.21 | 93.46 ± 0.23 | 93.42 ± 0.24 | −0.24 (−0.04 / −0.14 / −0.44) | AT-PRIOR | +0.05 | = prior |
| ResNet-110 C10, FLOPs 0.48 | 93.84 | 93.91 ± 0.39 | 93.94 ± 0.24 | 93.93 ± 0.21 | −0.04 (+0.22 / +0.09 / +0.04) | AT-PRIOR | +0.01 | −0.07 |
| ResNet-110 C10, FLOPs 0.40 | 93.84 | 93.80 ± 0.21 | 93.79 ± 0.18 | 93.65 ± 0.17 | +0.01 (−0.01 / +0.00 / −0.10) | AT-PRIOR | +0.14 | −0.37 |
| DepGraph ResNet-56, params 0.18 (5.5×) | 93.36 | 92.01 ± 0.21 | 92.28 ± 0.28 | 90.18 ± 0.32 | −0.27 (+0.23 / −0.02 / −0.30) | AT-PRIOR | +2.10 | not run |
| DepGraph ResNet-56, params 0.125 (8×) | 93.36 | 91.38 ± 0.33 | 91.68 ± 0.18 | 88.40 ± 0.44 | −0.30 (−0.38 / −0.34 / −0.47) | **BELOW-PRIOR** | +3.29 | not run |
| DepGraph ResNet-56, FLOPs 0.25 (4×) | 93.36 | 92.92 ± 0.15 | 92.78 ± 0.18 | 91.90 ± 0.32 | +0.14 (−0.02 / +0.06 / +0.19) | AT-PRIOR | +0.88 | −1.74 |
| DepGraph ResNet-56, FLOPs 0.125 (8×) | 93.36 | 90.64 ± 0.38 | 90.72 ± 0.29 | 88.84 ± 0.39 | −0.07 (+0.32 / +0.12 / −0.26) | AT-PRIOR | +1.87 | −1.70 |

### 5.2 The head-to-head: each point's agent, rule and strongest published method

Source: `docs/paper/tables/SPECTRA_head_to_head_23NOV.csv`, unchanged.
- **Reads.** "Δ" is the accuracy change from the original network, in points; FLOPs and params are percent changes. Ours are TEST 5k, mean ± SD over seeds; published rows are each paper's change on its own full test set.
- **Pair codes:**
  - **AP**: the earlier params agent (T6-fs) against the cost-aware rule;
  - **AF**: the earlier FLOPs agent (T4-F) against the floored FLOPs rule;
  - **CT**: the rule-blending agent (November) against the threshold rule (November, no batch-norm re-estimation).
- **Other marks.** Seeds are in brackets after the code. n/p means not published.

PRELIM.

| Network (original) | Point | Pair (seeds) | Agent Δ (FLOPs %, params %) | Rule Δ (FLOPs %, params %) | Strongest published Δ (FLOPs %, params %) | § |
|---|---|---|---|---|---|---|
| ResNet-56, DepGraph's, C10 (93.36) | params 0.38 (2.6×) | AP (5) | +0.36 ± 0.16 (−43.7, −62.0) | +0.28 ± 0.25 (−51.5, −62.1) | none at equal params | §408 |
| | FLOPs 0.39 (2.57×) | AF (5) | +0.02 ± 0.23 (−61.0, −52.6) | −0.12 ± 0.24 (−61.0, −53.9) | DepGraph +0.11 (−61.1, n/p); OCSPruner −0.51 at 0.388 (params −57.7) | §408 |
| | FLOPs 0.474 (2.11×), our pipeline | CT (1; rule 2) | +0.50 (−52.6, −52.5) | +0.18 ± 0.23 (−52.7, −44.6) | DepGraph +0.24 (−52.6, n/p) | §450, §456 |
| | FLOPs 0.474, inside DepGraph's code (original 93.68) | threshold rule re-measured after DepGraph's sparsity training (3) | not run | +0.11 ± 0.22 (−52.7, −43.6) | DepGraph run by us in its code (3): −0.05 ± 0.26 (−52.9, −49.9) | §450 |
| | FLOPs 0.25 (4×) | AF (5) | −0.44 ± 0.15 (−75.0, −69.6) | −0.58 ± 0.18 (−75.0, −70.0) | none | §408 |
| | FLOPs 0.125 (8×) | AF (5) | −2.72 ± 0.38 (−87.5, −88.6) | −2.64 ± 0.29 (−87.6, −89.0) | none | §408 |
| | params 0.18 (5.5×) | AP (5) | −1.35 ± 0.21 (−64.7, −82.0) | −1.08 ± 0.28 (−71.7, −82.0) | none | §408 |
| | params 0.125 (8×) | AP (5) | −1.98 ± 0.33 (−73.3, −87.5) | −1.68 ± 0.18 (−78.7, −87.5) | none | §408 |
| ResNet-56, OCSPruner's, C10 (93.00) | FLOPs 0.385 | CT (1) | +0.00 (−61.6, −54.4) | +0.10 (−61.6, −50.1) | OCSPruner −0.51 (−61.2, −57.7) | §456 |
| | FLOPs 0.468 | CT (1) | +0.10 (−53.2, −47.2) | +0.16 (−53.3, −41.5) | OCSPruner −0.17 (−53.1, n/p) | §456 |
| ResNet-110, C10 (93.84) | FLOPs 0.48 | AF (5) | +0.07 ± 0.39 (−52.0, −42.5) | +0.10 ± 0.24 (−52.0, −42.9) | CHIP +0.94 (−52.1, −48.3), from its base 93.50 | §408 |
| | FLOPs 0.464 | CT (1) | +0.22 (−53.6, −48.7) | −0.24 (−53.7, −42.8) | OCSPruner −0.06 (−53.6, n/p) | §456 |
| | FLOPs 0.40 | AF (5) | −0.04 ± 0.21 (−60.0, −51.1) | −0.05 ± 0.18 (−60.0, −51.2) | DECORE +0.00 (−61.8, −64.8), from 93.50 | §408 |
| | FLOPs 0.331 | CT (1) | −0.32 (−66.9, −62.2) | −0.32 (−66.9, −57.0) | none in our notes | §456 |
| VGG-16-BN, C10 (93.74) | FLOPs 0.465 | AF (5) | +0.18 ± 0.17 (−53.5, −88.0) | +0.14 ± 0.40 (−53.5, −88.7) | HRank −0.53 (−53.5, −82.9), from 93.96 | §408 |
| | FLOPs 0.34 | AF (5) | −0.51 ± 0.21 (−66.0, −92.7) | −0.28 ± 0.23 (−66.0, −93.0) | CHIP −0.24 (−66.6, n/p), from 93.96 | §408 |
| | FLOPs 0.324 | CT (1) | −0.38 (−67.6, −90.3) | −0.16 (−67.6, −85.9) | none in our notes | §456 |
| | FLOPs 0.251 | CT (1) | −0.18 (−74.9, −91.8) | +0.08 (−74.9, −86.8) | none in our notes | §456 |
| VGG-19, DepGraph's, C100 (73.96) | FLOPs 0.50 (2×) | AF (5) | −0.23 ± 0.40 (−50.0, −76.8) | +0.02 ± 0.54 (−50.0, −75.8) | SOSP-H −0.51 (−51.6, n/p) | §418 |
| | FLOPs 0.112 (8.9×), first convolution locked | AF (5) | −7.34 ± 1.45 (−88.8, −97.2) | −6.53 ± 0.77 (−88.8, −97.0) | DepGraph −3.11 (−88.8, n/p) | §418 |
| | FLOPs 0.112 (8.9×), unlocked | CT (3) | −5.50 ± 1.02 (−88.8, −96.0) | −3.81 ± 0.32 (−88.8, −93.0) | DepGraph −3.11 | §456 |
| | FLOPs 0.110 (8.84×), our pipeline | CT (3) | −5.63 ± 0.58 (−89.0, −96.2) | −3.40 ± 0.75 (−89.0, −93.3) | DepGraph −3.11 at 8.92×; one run of its released code on our GPU −2.97 | §450, §453, §456 |
| | FLOPs 0.110, inside DepGraph's code | threshold rule re-measured after sparsity training (3) | not run | −3.37 ± 0.83 (−89.0, −93.3) | DepGraph run by us (3): −3.36 ± 0.35 (−88.9, −93.7) | §450, §453 |
| ResNet-56, chenyaofo's, C100 (73.18) | FLOPs 0.48 | AF (5) | −1.32 ± 0.39 (−52.1, −25.8) | −1.40 ± 0.15 (−52.1, −26.2) | Jiang et al. +0.00 (−48.8, n/p) | §418 |
| VGG-16-BN, Tiny-ImageNet 64 px (61.52) | FLOPs 0.62 | AF (5) | −1.19 ± 0.62 (−38.0, −67.1) | −0.68 ± 0.30 (−38.0, −61.8) | Jiang et al. −1.04 (−37.9, n/p), a different VGG-16 | §418 |
| | FLOPs 0.48 | AF (5) | −1.52 ± 0.85 (−52.0, −75.4) | −2.78 ± 0.82 (−52.0, −76.0) | Jiang et al. −1.55 (−52.1, n/p) | §418 |
| ResNet-18, Tiny-ImageNet 64 px (65.44) | FLOPs 0.48 | AF (5) | −1.35 ± 0.40 (−52.1, −40.1) | −0.62 ± 0.32 (−52.1, −34.1) | none | §418 |
| ResNet-50, ImageNet (76.12) | FLOPs 0.48 (2.08×) | AF (1) | −0.88 (−52.0, −44.5) | −0.79 (−52.0, −39.6) | CHIP +0.00 (−48.7, n/p) | §427, §430 |
| | FLOPs 0.56 (1.79×) | AF (1) | −0.40 (−44.0, −34.5) | −0.24 (−44.0, −27.2) | CHIP +0.15 (−44.8, n/p) | §428, §430 |

### 5.3 The 4 December depth rows (§495; read 4 Dec 08:58 IST; PRELIM)

**What ran.** Table 1's own prior cells (§408), re-run with half of the FLOPs cut taken as whole residual blocks, shallowest first; the same rule narrows the rest. Everything else is unchanged: seeds 42 to 46, the 100-epoch recovery, the GPU type.

**Reproduction.** Two recorded cells re-ran without the depth keys and matched §408 to the logged digit (REPRO-EXACT).

| Point | Depth − Table 1's rule, TEST 5k | val | 10k | Seeds negative | Call | Params kept: depth / rule |
|---|---|---|---|---|---|---|
| DepGraph ResNet-56, FLOPs 0.39 (2.57×) | −0.43 (honest −0.39) | −0.36 | −0.40 | 4 of 5 | DEPTH-BEHIND | 0.512 / 0.461 |
| DepGraph ResNet-56, FLOPs 0.25 (4×) | −1.74 | −1.67 | −1.70 | 5 of 5 | DEPTH-BEHIND | 0.357 / 0.300 |
| DepGraph ResNet-56, FLOPs 0.125 (8×) | −1.70 | −1.44 | −1.57 | 5 of 5 | DEPTH-BEHIND | 0.190 / 0.110 |
| ResNet-110, FLOPs 0.48 | −0.07 | +0.03 | −0.02 | | LEVEL | 0.601 / 0.571 |
| ResNet-110, FLOPs 0.40 | −0.37 | −0.35 | −0.36 | 5 of 5 | DEPTH-BEHIND | 0.585 / 0.488 |

Beside the calls:
- Pooled over the 25 pairs, depth − rule is −0.86, with 3 pairs positive.
- At 4× the depth arm (91.05) is also below Table 1's even cut (91.90).
- Every arm lands on its FLOPs target. The depth arm keeps more params than the rule at every point and still loses.
- Both networks have 16 first-stage channels. On the thin networks of §492 the same rule gained (Phase 10).

### 5.4 The different-recipe caveat

Published rows are for orientation, never a contest. Nothing here claims to beat a published method.
- **Their own setup.** Each published row has its own base checkpoint, recipe, epochs and full test set. CHIP and DECORE start ResNet-110 from 93.50 (ours 93.84); HRank and CHIP start VGG-16 from 93.96 (ours 93.74). Jiang et al.'s Tiny-ImageNet VGG-16 is a different network.
- **Counters.** Published FLOPs count only convolutions and linear layers; for the same cut ours reads 0.2 to 2 % (relative) more FLOPs kept. DepGraph publishes speed-ups only, so no parameter count is attributed to it (§447).
- **Our recovery lifts the unpruned network too**: +0.64 to +1.38 on DepGraph's ResNet-56, about +0.4 to +0.7 on ResNet-110, about +0.56 on VGG-16. So honest changes are lower than raw ones.
- **ImageNet is one seed.** Its intervals cover only the sampling of test images, so it gets no call.
- **Like for like.** Every SPECTRA claim is a same-pipeline contrast (Wang et al. 2023's setup S3.2, which also fixes the recovery); most published comparisons are at S2.
- **Inside DepGraph's own code** the training-free rule matches DepGraph and does not lead it (§450, §453).

## 6. Every idea tried

**Origin**: ours (Ido and the project), Gilad, literature, or NEON (Hirsch & Katz 2022). **Verdict**: adopted, rejected or open. Results are TEST 5k unless stated. All rows are PRELIM.

| Idea | Origin | Result | Verdict | § |
|---|---|---|---|---|
| Replace the cut layer and train it alone | NEON | killed on every CNN construction | rejected | §156, §163, §176 to §187 |
| Keep the surviving filters, fine-tune the whole network | ours | the recovery of every later row | adopted | §12, §150 |
| Least-squares consumers (A-LSQ); a PCA-generated layer (C-PCA) | literature (He et al. 2017); ours | worse than keeping the filters | rejected | §126, §127 |
| Disjoint 5k val and TEST halves, origin control, last epoch kept | ours | the protocol since 29 Sep (last epoch since 8 Oct) | adopted | §141, §235, §330 |
| Cosine from lr 0.1 (Le & Hua 2021), CUDA graphs, batch 256 (G2) | literature; ours | CUDA graphs give the same accuracy ×3.26 to ×4.71 faster | adopted | §251, §324, §348 |
| lr scaled with batch (Goyal et al. 2017); 25 to 75 epochs | literature; ours | no gain; 75 safe, 50 and 25 cost | rejected | §314, §326, §334 |
| Deterministic recovery; a faster cut walk (E1) | ours | exact repeats; walk 3.3 to 4.4× faster, bit-identical | adopted | §397, §433, §438 |
| One cut instead of a walk | literature question (Renda et al. 2020) | sens ONE-SHOT-EQUIVALENT on DepGraph's ResNet-56 and VGG-19; COST-TRADE on the thin ResNet-56 | adopted | §309, §319 |
| Distillation during recovery (KD) | literature | −0.16 at FLOPs 0.45, −0.91 at 0.20 | rejected | §444 |
| Staged cuts with short fine-tunes (STAGED) | ours (Ido's ideas page) | staged − one-shot −0.34 (val +0.51, 10k +0.08) | rejected | queue row STAGED, not ledgered |
| Walk rewards (tolerance, in-band linear, area, fixed target) | NEON; ours | every walk agent collapsed onto mild | rejected | §248, §331, §339 |
| Why does CIFAR-100 not prune? | Gilad (3 Sep) | the reward band was empty | led to the CIFAR-100 recovery gate | §52, §55, §148 |
| Greedy walk control (Gilad's name for the L1 profile) | Gilad | no better bar than mild | rejected | §173, §226 |
| Whole plan as the action, eight plans against their mean | ours; POMO (literature) | LEARNS (+2.35, +2.20 over mild) | adopted | §332, §341, §346 |
| Reward: raw cut | ours, by measurement | valid near the rules, backwards on the fragile net | adopted for FLOPs lines | §340, §375 |
| Reward: BN-recalibrated cut (EagleEye) | literature | LEARNS-MORE +0.45 | superseded | §378, §383 |
| Reward: 32 SGD steps | ours | the params agent of record | adopted | §387, §406 |
| Reward: one epoch, warm-started; 125 recovery steps | ours | level at five seeds; C2-BEHIND | rejected | §417, §481 |
| One agent for both budget types | ours | FAILS | rejected | §360 |
| FLOPs agent as a bounded correction to its rule | ours | +1.07 over unbounded | adopted | §365, §405 |
| Keep floor, deeper range, seed ensemble, normalised advantages | ours | no gain; none removes the collapse; the deeper range hurts | rejected | §364, §376, §377, §386, §421 |
| Smaller, larger or rule-input encoders | ours | larger ties; smaller loses at 25 % | rejected | §422, §426 |
| Blend four rules per network | ours | +0.73 over the prior (LEVEL); ties the threshold rule | superseded | §441 |
| Learner upgrades (averaged weights, cosine lr, entropy bonus) | ours (Ido, 26 Nov) | 64 to 76 % of a planted optimum, bar 75 % | adopted in the retrain; the learner study is closed | §473, §475, §494 |
| Expert iteration; copying best plans | literature | no better | rejected | §478, §479 |
| Weighted regression with a trust region (MPO, V-MPO style) | literature | 1.35× and 1.36× further | rejected | §494 |
| Sensitivity rule; keep residual streams whole | literature (PFEC) | about +1 over the even cut on thin ResNets | basis of the FLOPs prior | §307, §321, §357 |
| Cost-aware rule | literature form (Chen et al. 2020) | +0.39 to +0.47 over sens at equal params | adopted (params prior) | §355 |
| More cut rates per group (SPDY-style curves, √κ probe) | literature | below the rule | rejected | §424 |
| Threshold rule | literature (Li et al. 2017; NNI, PaddleSlim) | +0.64 over the FLOPs prior on 13 C100 nets; level on C10 | reported beside every row | §440, §470 |
| Re-estimate BN before each probe (RAR) | ours (Ido's ideas page) | +0.46 at equal FLOPs, −0.93 at equal params | the strongest rule at equal FLOPs | §448, §451 |
| LAMP; global magnitude | literature (Lee et al. 2021) | narrow wins; LAMP collapses on residual nets | rejected | §442 |
| Validation fallback (FB); seven-way pick; 28 other judges | ours | FB removes the collapse (+0.58); the rest no better | FB a labelled variant | §409, §432, §443 |
| Per-network search: random best-of-100, AMC, same-network policy gradient | literature (Li et al. 2022; He et al. 2018); ours (Ido) | agent above random search; AMC below agent and rule; policy gradient = rule's best of 24 | comparators | §396, §469, §480 |
| A 10- or 20-epoch recovery as judge | ours | no; +0.32, mostly selection | rejected | §472, §474 |
| Surrogate on recorded outcomes (P4) | ours | NO-SURROGATE | rejected | queue row P4, not ledgered |
| The rule's widths inside DepGraph's code | ours (Ido's ideas page) | level with DepGraph | reported | §450, §453 |
| Withhold families; bigger or smaller catalogs | NEON's rotation; ours | −0.35 cost; 3 to 5 nets match 10; 88 no better | no lever | §363, §415, §445, §485 |
| Train on families no CIFAR table tests; sealed read (SW) | ours (Ido) | final agent frozen; behind rarF on development nets | open | §446, §464 |
| Accuracy-limit mode | NEON's preference | the same size as the rule | reported | §423 |
| Two budgets at once (two-knob rule) | ours (Ido, 1 Dec) | agent level with the tilted rule | a tool | §487 |
| ImageNet ResNet-50 at published points | Gilad (GO via Ido, 5 Nov) | within 0.2 of the rule, one seed | reported | §427 to §430 |
| Remove whole residual blocks, shallowest first | ours (Ido, 1 Dec) | +1.02 on 12 unseen nets; behind at Table 1's points | open (width condition) | §484 to §492; DLIT |
| Gate depth on the accuracy right after the cut | ours (Ido) | no signal | rejected | §489 |
| **NAP2-v2 early-training signals as a judge** | **Gilad (23 Nov)** | cut-time predictor τ +0.081 (§454); trajectory features −0.120 (§461); our NAP2-v2-style judge τ +0.490 against +0.518 for the val read, pick +0.027 (§476, §477) | rejected as a judge, in our setting | §454, §461, §476, §477 |
| **Equilibrium reward (accuracy plus a price on size)** | **Gilad (23 Nov)** | read before recovery it loses 2.3 to 7.8 utility; per-network size has room (+1.85), but a short recovery cannot choose it and a learned head loses to the nearest-network rule (−0.59) | head rejected; the room stays a ceiling | §455, §457, §459, §462, §466, §468 |
| **Backtracking (propose, observe a short recovery, revise)** | **Gilad (23 Nov)** | not run; the nearest recorded result, two-stage re-planning (19 Oct, before the suggestion), was level with one shot | open | §411 |

## 7. What is open on 4 December

As the records state them, with no new recommendation.

1. **DLIT is ledgered** as §495 (read 4 Dec 08:58 IST).
2. **Depth needs a width condition.** Thin residual networks gain (§492); standard-width ones lose, at Table 1's points and on the agent's training networks (§495).
   - The overview's Section 0 names the next room screens: a width-conditioned rule, or a per-network choice from measurements taken during pruning (the accuracy after each block removal, with batch-norm statistics re-estimated).
   - The width-conditioned rule was registered on 4 Dec at 16:31 IST (queue row WCOND): blocks are removed only where the first residual stage has at most 10 channels, a threshold fitted on the agent's training networks on val alone. Its confirmation on 24 networks never used made no call (§498): the rule alone cannot reach FLOPs 0.20 on the four 3-channel networks. Beside, depth gains +1.37 at widths 3, 7 and 9 and +0.24 at 11, 13 and 15, and at 16 channels the gain differs by checkpoint family (thin-res-net level, chenyaofo −1.85). Which property predicts the gain is open.
3. **How to state the contribution** (overview Section 0). The two candidates:
   - "The frozen agent learns, from data, which rule fits which network, including when to remove blocks, and transfers it."
   - "The agent beats every rule." No registered call supports this one.
4. **An accuracy-tolerance agent in NEON's sense**, which chooses how far to prune each network. Its key predictor failed twice (§467, §468).
5. **Backtracking** (Gilad, 23 Nov) is neither registered nor run.
6. **The sealed read** (queue row SEALED) is registered and held.
   - It covers 38 sealed networks on a fixed FLOPs grid (0.60, 0.45, 0.30, 0.20), with the calls at 0.45.
   - After §481 its agent arm stays the final agent of record (Ido's decision, D7-3).
   - The row records no sealed cell as submitted.
7. **The T1 study's params side (t1p) has no ledger section.** T2's params folds never started.
8. **The filter level (Gilad, 4 Dec).** With a short recovery the choice of filters has room (§499, FILTER-ROOM at 1 and 5 epochs; at 5 epochs FPGM beats L1 by +0.57), so a filter-level selector's bar there is FPGM. The data-driven selectors (Taylor, the measured per-channel cost) lose to FPGM at 5 epochs and fall below L1 (§500); FPGM's lead holds its size at a second seed (+0.51, OPEN). Scoring each channel alone, from weights or from data, does not reach the one criterion built on redundancy among a layer's filters, which pointed a filter-level agent at seeing a layer's filters together. A data-driven redundancy selector then lost to FPGM too (§501, −1.62 over two seeds). At short recovery FPGM is the bar, +0.54 over L1 pooled over two seeds, and every data criterion tried so far picks worse survivors than FPGM and L1. FILT is ledgered as §496: the choice of filters matters (random filters lose 0.68 to L1), but no existing criterion beats L1 (OPEN). Registered the same afternoon: FSHORT (running), the same criteria at 1 and 5 recovery epochs (where the literature finds that selection matters most), and LATADD, whether a per-layer latency table predicts the measured GPU latency of a whole pruned network (read as §497: the table is near exact, FLOPs is not). Data-driven selectors (Taylor scores on training batches, and a measured per-channel cost) are built, tested and committed behind the same default-off flag (queue row FSEL); their cells follow FSHORT's read.
8. **Not ledgered:** STAGED, P4 and UNTRAINED (DLIT and the training-network width split are in §495).
9. **The paper.** Every table is PRELIM. The paper skeleton still lists the final five-seed Table 2 (§405, §406, §413, §416), the Pareto panels and the coverage map.
10. **The direction from the 4 December meeting** (overview Section 0, item 8). Restore the filter-level ("trees") view next to today's layer-level ("forest") view:
    - statistics at the network, layer and filter levels at once;
    - filter-level cut decisions beyond the L1 rule, possibly ranked across layers jointly;
    - later, gentle iterative cuts.

    No queue row registers it yet.

## 8. A second look at August to October (5 December)

On 5 December the August–9 October record was re-read in full (proposal, BERT paper, your meetings, NEON, ledger §1–§345, design documents) and checked against the ledger. The overview's update of 5 December gives the reading; this table lists each decision that does not hold up.

| Decision | Closed when, on what | Why the evidence was weak | Status on 5 December |
|---|---|---|---|
| A second agent that picks which filters survive (S3, your 1 October question) | 3 Oct, on S2's harm call: −0.87 against a −0.86 bar, one network (§192) | S2 tested a supervised imitator of a one-channel oracle at a 40-epoch per-cut recovery; the RL selector was never built; its reopening condition (a BN-recalibrated reward) was met in mid-October (§378–§383) | Reopened as a question: filter choice matters at short recovery, FPGM +0.54 over L1 pooled (§499–§501) |
| Which filters are cut, with a short recovery | §188, §219, on the 40-epoch read | FPGM was +1.72 after one epoch on VGG-16 and the lever fired on 3 of 3 networks | Re-found 4 Dec at 5 epochs (§499); at 1 epoch with a decaying rate FPGM beats L1 by +1.67 over two seeds (§505; the first 1-epoch rows ran at a rate that never decayed, §503) |
| Keep residual streams whole on thin networks (`inner`) | §162, +1.50 and +2.10, dismissed against a walk with data augmentation worth about 5 points | Confounded by the recipe; later +0.59 over the params rule at 0.69× its FLOPs (§372) | Never in a later rule menu; to be added beside depth |
| Least-squares compensation of the reading layer | §126, one seed, memorised val, mild cuts with a fine-tune after each cut | That regime erases compensation | Re-tested 5 Dec as a short-recovery step: level with plain L1 at 5 epochs (−0.37), worse on WRN-16-4 (§503); as a cheap reward still untested |
| Frozen BERT as the encoder ("do not reopen") | §16, 13 Aug | One seed, TEST from training logs; BERT was the kindest arm on the easy network | The encoder is not the bottleneck today (§422, §426); pretraining an encoder on many networks was never tried |
| CIFAR-100 kept out of training | §210, one network and one seed per arm | "CIFAR-100 never prunes" was mostly memorised validation (§55: −28.4 on val against −7.5 on TEST) | Superseded: most of today's room is on CIFAR-100 (§436) |
| The step-by-step walk agents | Abandoned 9 Oct | About 20 episodes per network and a noise-dominated step reward; the control that separates the sequence from the signal (the walk with a rule-relative reward) never ran | Abandoned, not refuted |
| A search control with no RL (CEM) | Planned 8 Oct, beside the agent | Never run | Separates a weak learner from a small room |
| NEON's reward | Every NEON-reward arm, Aug–Sep | Run where the tolerance never binds; our code follows NEON's code, not the paper's equation | Never tested in its regime |
| Multi-shot with an agent | §411 | The agent was never trained on already-pruned networks | Agent part untested |
| The size of each network's cut | A fixed target since October | NEON's agent learned exactly this; ours learns the split, where the rule is strong | Room against one common size (ceiling +3.52, §468), but only +0.50 against a common size per dataset, and a chooser learned across networks is level with that rule (+0.21, §504); your equilibrium request |

---

**Sources:** the glossary (sections 1 to 11); the overview for Gilad (all, with Section 0); the draft (status, evidence board, §5.1, Appendices A and B); the paper skeleton; the ledger's section headings (§443 and §492 bodies checked); the 23 Nov head-to-head CSV; the queue rows DLIT, T1, T2, SEALED, STAGED, P4 and UNTRAINED.
