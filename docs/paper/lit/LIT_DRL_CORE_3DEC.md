# Is SPECTRA's learning core current? Estimators, sample reuse, critics and exploration for a one-step bandit with expensive, noisy rewards (3 Dec 2026)

Compiled 3 Dec 2026 by the spectra-literature subagent for the science sitting. Read-only except this file: no git, no cluster, no torch.

**Question (Ido, 3 Dec).** Leaving the pruning specifics aside, is the agent's learning core (algorithm, estimator, architecture, optimisation) as good as current methods allow, in learning capacity and in sample efficiency? Which improvements are most likely to help, with weight on 2024–2026 work?

**How sources were read.**
- 80 arXiv records through the arXiv API (title, authors, date, comment, abstract). Every ID resolved to the intended paper.
- 16 full texts converted with `pdftotext`, read only at the passages cited.
- 5 proceedings pages: ACL Anthology, PMLR ×2, NeurIPS, mlanthology. 1 Crossref record. 10 web searches, used to find papers and check venues, never as evidence.
- In-house: `src/plan_trainer.py` (docstring; loss and step, lines 1293–1350), `src/plan_agent.py` (`PlanPolicy` and sampling helpers, 757–898), the planted benchmark `scripts/_tmp_s26nov_av2_plant.py` (reward, 145–222), ledger `## NNN.` headings only, and `LIT_DRL_SOTA_FOR_SPECTRA_26NOV.md` ("the 26 Nov scan"; its cards B1–B5, E1–E6 and F1–F7 are not repeated).

**Labels.**
- [V full: §] = read in the full text this session; [V abs] = abstract; [V record] = arXiv or Crossref record, or a proceedings page. [R §N] = our ledger heading; [R scan] = the 26 Nov scan. [H] = my inference or arithmetic; [U] = not verified.
- Every planted-benchmark number is a synthetic-reward diagnostic, never a result. "Paired ratio" = a config's distance to the planted plan over the bundle's, so lower is better (§478).

**Acronyms.**
- RL = reinforcement learning (DRL = deep RL). REINFORCE = the score-function policy gradient. KL = Kullback–Leibler divergence. IS = importance sampling.
- POMO = policy optimisation with multiple optima (a shared mean baseline over K siblings). RLOO = REINFORCE leave-one-out. PPO = proximal policy optimisation. GRPO = group relative policy optimisation (PPO with group-normalised advantages and no critic).
- ES = evolution strategies. CMA-ES = covariance matrix adaptation ES. NES = natural ES.
- AWR = advantage-weighted regression. MPO and V-MPO = maximum a posteriori policy optimisation and its on-policy variant. RWR = reward-weighted regression. SIL = self-imitation learning.
- CRN = common random numbers. NCO = neural combinatorial optimisation. LLM = large language model. RLHF = RL from human feedback. BBO = black-box optimisation. SD = standard deviation. Pass@k = success within k samples.

---

## 0. Findings first

1. **The core is standard for its class.** Plan-as-one-action, REINFORCE with an 8-plan mean baseline, CRN pairing and Adam with clipping, plus the built options (rank or batch-level advantages, mirrored draws, weight averaging (EMA), cosine decay): this is where 2024–2026 practice converged for critic-free one-step problems (RLOO [2], REINFORCE++ [8], Dr. GRPO [5], ES [40]). The one default that current advice argues against is the per-instance SD division still on the lines of record [5; R scan B2].
2. **Three things are behind practice for expensive rewards** [H]: each reward is used for one gradient step and then discarded; nothing models the reward, so no information is pooled across evaluations; and one scalar reward is spread over tens to hundreds of independent noise dimensions, with no per-group credit. The exploration scale σ is untuned rather than behind.
3. **One identity orders the options** [H]. With a fixed-σ Gaussian, ∇_μ log π(a_k) = (a_k − μ)/σ², so REINFORCE, rank-REINFORCE, best-of-8 copying, AWR, V-MPO and the cross-entropy method are all weighted regressions of μ toward its own samples, differing only in each sample's weight and the number of steps. The one estimator change in §478 that came closer than the bundle on every seed is that family's top-1 extreme: copying the best of 8, at paired ratios 0.929 and 0.910 (3 of 3 seeds on both lines), and 0.774 at FLOPs 0.20 on the blending line once deep budgets were trained (4 of 5 seeds, §479) [R].
4. **The planted benchmark is noise-limited and favours some candidates by construction** [V: plant script; H]. Its noise SD equals the untrained within-instance signal SD, and its planted tilt is i.i.d. per group, additive and quadratic: structured exploration cannot help there, and an additive critic is exactly specified there.
5. **The real room is small** [R §488]. A per-network choice beats a family-keyed rule by TEST 5k +0.20 [+0.06, +0.36] (val +0.23, 10k +0.22). Learner upgrades raise the share of a small room that is captured; they cannot create room (the 26 Nov scan's Finding 2 [R scan]).
6. **Recommendation** (§3). Step 0 costs no GPU and runs first: a noise-free run (capacity against noise) and an information-ceiling fit. Then #1, a V-MPO-style weighted-regression update with a KL trust region and several steps per batch. Then #2, a learned additive critic used as an unbiased control variate (Q-Prop style), built only if step 0 shows a gap.

## 1. Status: where the core stands

### 1.1 The learner in the field's terms
- **An amortised ES.** Per instance, Σ_k A_k ε_k/σ with A_k = r_k − r̄ is the ES gradient estimator with mirrored draws available [40; R scan B4]. Here it is taken in action space and amortised: the network maps (network, budget) to μ, so what one instance teaches moves the plans of similar instances [H].
- **2025–2026 confirmations that this class is current.**
  - GRPO-style group advantages are being adapted to black-box combinatorial optimisation [61, V abs].
  - ES "matches or exceeds GRPO in single-task accuracy" in LLM post-training [62, V abs].
- **The weighted-regression view** [H]. −Σ_k w_k log π(a_k|s) has gradient −Σ_k w_k (a_k − μ)/σ² in μ. The weights per method:

  | Method | Weight w_k |
  |---|---|
  | REINFORCE | A_k (signed, linear) |
  | Our rank option | centred ranks |
  | Best-of-8 copy | 1 on the best, 0 elsewhere |
  | AWR | exp(A/β), clipped at 20 [21, V full: §3.3, App. C] |
  | V-MPO | softmax(A/η) over the top half [19, V full: §4.2] |
  | Risk-seeking policy gradient | 1 above the (1 − ε) quantile [24, V full: §3] |

  Advantage Weighted Matching (AWM) found the same structure in diffusion models. It describes their policy gradient as "an implicit form of score/flow matching with noisy targets", and advantage reweighting gave "up to 34× speedup" over Flow-GRPO [26, V abs].
- **Every update is clipped** (§473) [R]. The step length is therefore set by the clip and Adam, not by the advantage scale [H]. Comparisons between weight shapes must match update norms.

### 1.2 Standard and fine
| Component | Current practice it matches | Note |
|---|---|---|
| One action per plan; K = 8 sibling mean baseline; CRN | POMO [1, V record]. RLOO beat PPO in one-step RLHF, and PPO's clip was rarely active there [2, V page; claims R scan B1, B3] | The mean baseline is (K−1)/K of RLOO's, a constant the learning rate absorbs [R scan B1] |
| Rank or batch-level advantages (built) | Dr. GRPO: per-group SD division gives questions whose rewards barely differ "higher weights" [5, V full: §3.1]. REINFORCE++ normalises over the global batch [8, V abs] | The lines of record still divide per instance (`NORM_ADV=1`) [R scan B2] |
| Mirrored draws, rank utilities | ES and NES fitness shaping [39, 40; R scan B4] | — |
| Adam, global-norm clip 1.0, zero-initialised head, EMA, cosine decay | Initial action distribution and a small last layer matter [44; R scan B5] | The learning rate was never swept (audit F6) [R] |
| Transformer encoder with residuals and LayerNorm | SimBa's three parts: input normalisation, a residual block, LayerNorm [45, V abs] | Two of three are native; the state standardiser is fitted once [R scan] |
| Instance prioritisation (ROOM, after Prioritized Level Replay; built) | DAPO's dynamic sampling [6, V full: §3.2]; Reinforce-Rej [14, V abs]; difficulty-targeted selection [13, V abs] | — |
| Expert iteration (EXIT, built) | NCO self-improvement takes the best sampled solution "as an expert trajectory" [25, V abs] | No better than the bundle: paired ratios 1.092 and 0.994 (§478) [R] |

### 1.3 Behind, for expensive rewards
1. **Each reward is used once.** The trainer takes one Adam step per 4 instances and keeps nothing (`plan_trainer.py` 1336–1350).
   - Expensive-oracle practice reuses rewards. Augmented Memory reuses oracle scores "to update the model multiple times" and set a new state of the art on the PMO benchmark (19 of 23 tasks) [17, V abs]. Symmetric Replay Training replays high-reward samples through symmetries, with no new reward calls, for combinatorial problems with costly rewards [59, V abs].
   - PMO found that most "state-of-the-art" molecular optimisers failed to beat their predecessors at a 10,000-query budget [18, V abs]. Its top method was REINVENT, a REINFORCE learner with a prior [18, V full: §3.2, App. B.24].
   - In LLM RL, GRPO's DeepSeekMath run had "a single update following each exploration stage" [4, V full: §4.2], DAPO takes 16 gradient updates per rollout step [6, V full: §4.1], and rollout replay with data selection cut GRPO fine-tuning time by 23–62 % [13, V abs]. "Strict on-policy sampling is suboptimal when generation is expensive" [12, V abs].
2. **No model of the reward.** Where each evaluation is costly, a learned model of the objective is the main lever: reward models in RLHF [34], a critic used as a control variate [27, V full: §3.2], model-based optimisation [33, V abs].
3. **Credit over many independent noise dimensions.**
   - Confining ES search to a subspace of dimension k much smaller than the full n can give "a potentially large reduction in variance", at a "safe" bias [41, V full: §3.3].
   - An action-dependent baseline gave "around 10% faster convergence" on synthetic target-matching tasks of 12–2,000 action dimensions [29, V full: Table 1]. This is the closest published analogue of our plant.
4. **The exploration scale is untuned.** σ0 and its floor follow a fixed schedule [R scan B5]. Two CMA-ES findings bear on it:
   - on noisy functions, larger test steps with an unchanged update step "can be advantageous" [38, V full: §2];
   - step-size adaptation "fails to adapt nearly optimal step-sizes on very noisy objective functions" [38, V full: §4].

**Not behind.**
- Encoder capacity: the encoder ablations tie (§422) [R scan].
- Reach: the planted plan is one plan from the rule, so far exploration is not needed [H].
- Out-of-range budgets: this is data coverage, not the learner. Training near 0.45 and 0.20 lets both lines reach 0.20 (§479) [R].

### 1.4 What the planted benchmark can and cannot decide (plant script, lines 145–222) [V]
- **The reward.** r = −S Σ_g c_g (log w_g − log w*_g)² + Gaussian noise, where c_g is the group's share of the saved MACs (multiply-accumulates).
  - S scales the untrained trainer's within-instance reward SD to the SD measured on the line of record, and the noise has that same SD.
  - So signal and noise start equal, and the end of training is dominated by noise [H].
- **The planted target.** The tilt is i.i.d. Gaussian per group, seeded by the network's name, plus a budget trend. Hence [H]: an additive per-group critic is exactly specified here; low-rank or feature-structured noise cannot help here; and since noise is drawn per read, CRN pairing is not reproduced.
- **What has worked so far.** §475's gain came from cosine decay and weight averaging, that is, from averaging the noise [R]. Measure how close the learner already is to what its evaluations can support before adding machinery (§3, step 0).

## 2. Ranked candidates

| # | Candidate (family) | Expected effect on planted capture at fixed evaluations [H] | Cost | Risk | Cheapest deciding test |
|---|---|---|---|---|---|
| 1 | Weighted-regression update with a KL trust region, E steps per batch (V-MPO, MPO, AWR, RWR; generalises best-of-8) | At least the top-1 copy's 0.91–0.93, plausibly lower | low | low–moderate | Weight shape × E at matched update norm |
| 2 | Learned additive critic as an unbiased control variate, later as a guide (Q-Prop, Stein, factorised baselines, COMA) | Large only if step 0 shows a gap; the published analogue is ~10 % faster convergence | moderate–high | moderate as a guide | Offline: critic gradient against the planted direction, same evaluations |
| 3 | Exploration scale: σ0, floor and K at equal evaluations; then a learned per-group σ with a floor (CMA-ES, NES) | Unknown sign; any gain most likely late in training | zero code | low | σ0 × floor sweep, K ∈ {8, 16} |
| 4 | Sample reuse: clipped passes with a plan-level ratio; a small replay with asymmetric weights (PPO, GRPO, GSPO, CISPO, TOPR, AsymRE, SIL) | At most what a tuned larger step gives; little at the noise floor | low–moderate | moderate (collapse at high reuse) | Learning-rate sweep first, then E ∈ {1, 2, 4} |
| 5 | Spend evaluations where the signal is: a two-plan pre-screen of flat instances (DAPO, Reinforce-Rej) | Proportional to the flat share; zero on today's default plant | low | low | `--flat` at the measured share, screen on and off |
| 6 | Structured low-dimensional exploration (Guided ES, gSDE, ASEBO) | ≤ 0 on the current plant by construction; positive only if the room is structured | low–moderate | low (safe bias) | A structured plant beside the current one |
| 7 | Network and optimiser hygiene for small-data RL (SimBa, BRO, SimbaV2, resets, HL-Gauss) | About 0 for the policy; matters inside #2 and #4 | low | low | Only within #2 and #4 |
| — | Not now: neural contextual bandits, amortised BBO and learned optimisers, best-of-K objectives | §2.8 | high | — | — |

### 2.1 Weighted-regression update with a trust region (rank 1)
- **Method.** Replace REINFORCE's signed linear weights with V-MPO's E-step: keep the top half of the K advantages, weight them by softmax(A/η) with η learned by a convex dual loss, and fit μ by weighted maximum likelihood under a KL bound between successive policies, taking several steps per batch while the KL stays inside the bound. The AWR variant uses w = exp(A/β), clipped at 20, with a replay buffer of 50k samples [21, V full: §3.3, App. C]. A pairwise form, BOPO, scales its loss by objective differences within best-anchored pairs [60, V abs].
- **Citations.** V-MPO [19], MPO [20], AWR [21], RWR [22], risk-seeking policy gradient [24], NCO self-improvement [25], AWM [26], BOPO [60], RAFT++ and Reinforce-Rej [14], negative-sample reinforcement [15].
- **Evidence.**
  - V-MPO: "learning improves substantially if we take only the samples corresponding to the highest 50% of advantages". It likens this to CMA-ES and allows "any rank-preserving transformation" [19, V full: §4.2].
  - RAFT++ trains on the best samples only, with clipped IS. On Qwen2.5-Math-7B it averaged 56.1 % against GRPO's 56.3 %; on LLaMA it beat plain REINFORCE, 27.6 % against 24.2 % [14, V full: §5, Table 1].
  - But positive-only learning "leads to faster convergence and entropy collapse" [14, V full: §5.1]. Reinforcing only correct answers degrades Pass@k at large k [15, V abs].
- **Why it fits** [H].
  - The η → 0, top-1 limit is our measured winner (§478, §479).
  - σ follows a schedule, so the entropy collapse that limits positive-only learning in LLMs cannot occur here. The analogous risk is the mean chasing a noise-selected winner, which top-half averaging and a learned η reduce relative to top-1.
  - For a fixed-σ Gaussian the KL bound is ‖Δμ‖²/(2σ²). It is cheap, and it makes several steps per batch safe.
- **Expected effect** [H].
  - At least the top-1 copy's 0.91–0.93 in range (§478) and 0.77 at FLOPs 0.20 on the blending line (§479); plausibly better.
  - Part of the top-1 gain may be step length rather than weight shape, because every update is clipped (§473).
- **Cost.** Low [H]. EXIT already computes "minus the policy's log-density" of a target and replays buffered targets (`plan_trainer.py` 1307–1311, `exit_replay`). Add K weights, a scalar η with its dual loss, a KL term and an E-step loop: about 80–120 lines behind a default-off flag.
- **Risk.** Low–moderate: η and the KL bound need a short sweep, and noise-selected winners matter most at high noise.
- **Deciding test.** Planted benchmark, 24,000 instances, both lines, seeds 42–44, paired against §475's bundle. Weights: the bundle's rank-REINFORCE, the top-1 copy, AWR exp(A/β), and V-MPO top-half with a learned η, each at E ∈ {1, 4}; plus a bundle arm whose learning rate is raised to match the best arm's mean update norm.

### 2.2 Learned additive critic as an unbiased control variate (rank 2)
- **Method.** Fit Q_w(s, z) ≈ r on every evaluated (instance state, sampled scores, reward). The problem has one step, so this is plain regression.
  - Use it first as Q-Prop's control variate: gradient = Σ_k (A_k − [Q_w(s, z_k) − mean_j Q_w(s, z_j)]) ∇log π(z_k) + ∇_z Q_w(s, μ) ∂μ/∂θ. This is unbiased for any Q_w.
  - "Conservative" Q-Prop switches the control variate off where its covariance with the advantage is not positive [27, V full: §3.2].
  - Only later, use Q_w to pre-screen candidate plans or take pathwise steps, as in DDPG (deep deterministic policy gradient).
- **Architecture** [H].
  - Make it additive per group: Q = b(s) + Σ_g q(h_g, z_g, κ), where h_g is the encoder's output for group g, plus a small interaction term.
  - This gives per-group credit, the counterfactual baseline of COMA, which "marginalises out a single agent's action" [31, V abs], and closed-form Gaussian expectations.
  - Train on within-instance differences, to use the CRN pairing, with a classification (HL-Gauss) loss. That loss's benefit stems "primarily ... from its ability to mitigate ... noisy targets and non-stationarity" [35, V abs].
- **Citations.** Q-Prop [27], Stein control variates [28], factorised baselines [29], "Mirage" [30], COMA [31], Conservative Objective Models (COMs) [33], reward-model overoptimisation [34], HL-Gauss [35].
  - 2025 context: a value model (VAPO) beat the value-free DAPO and DeepSeek-R1-Zero-Qwen-32B "by more than 10 points" on AIME 2024 [36, V abs]. [H] That is token-level value in a multi-step task, so it is only indirect support here.
- **Why it fits** [H].
  - A reward costs seconds to a minute; a regression step costs milliseconds.
  - With no environment dynamics there is no bootstrapping: the critic is supervised learning on a growing buffer (192,000 rows at full length).
  - It pools evaluations across instances and over time, which a single-use estimator cannot, and it gives each group its own credit.
- **Expected effect.**
  - Action-dependent baselines gave "around 10% faster convergence" at high dimension [29, V full: Table 1].
  - Learned state-action baselines "do not in fact reduce variance" in common benchmarks; the earlier gains came from implementation details [30, V abs].
  - In NCO, a greedy-rollout baseline was "more efficient than using a value function" [32, V abs].
  - So the control-variate gain alone is modest. The larger potential is pooling, bounded by step 0 [H].
- **Cost.** Moderate–high [H]: a critic module (its own encoder, or a head on a detached copy), a buffer, a regression step per batch and the control-variate term. About 200–300 lines plus tests.
- **Risk.** As a guide: optimising a learned proxy "too much can hinder ground truth performance" [34, V abs]; optimisers find designs that "fool" the model [33, V abs]; and in-house, our re-implementation of AMC's DDPG search [37], run per network, sat below the rule (§469) [R]. As an unbiased control variate, the worst case is added variance [27, V full: §3.2]. The plant favours an additive critic by construction.
- **Deciding test.** Offline first, with no trainer change. Log one planted run's (state, z, r) and fit the critic on the first N evaluations. Compare (i) the cosine between ∇_z Q at μ and the true direction to the planted plan with (ii) the cosine of the REINFORCE estimate from the same N evaluations. Repeat on a plant with pairwise interactions between groups. Go online only if (i) clearly beats (ii).

### 2.3 Exploration scale: σ and K at equal evaluations (rank 3)
- **Method.** Sweep σ0 and its floor, for the scores and, on the blending line, the logits. Sweep K ∈ {8, 16} at equal evaluations (half the instances at K = 16). Only if the sweep moves the result: a learned per-group log σ head with a floor.
- **Citations.** CMA-ES tutorial [38], NES [39], ES [40], What Matters [44].
- **Evidence.**
  - CMA-ES: on noisy functions, larger "test steps" with the update step "unchanged" can help [38, V full: §2].
  - Increasing the population size "usually improves the global search capability and the robustness" [38, V full: App. A].
  - Step-size adaptation fails on very noisy functions [38, V full: §4].
- **Why it fits** [H].
  - For: the trainer already separates the test step (σ) from the update step (Adam's learning rate). On a quadratic reward with fixed noise, the spread of the K rewards grows with σ while the noise does not. The quoted metric reads the mean plan, so a larger σ costs nothing in it.
  - Against: the residual line decodes 0.3·tanh(z/0.3), and its σ runs from 0.25 to 0.1 [V: trainer docstring; plant `LINE_ENV`]. A large σ saturates the decode and flattens the reward.
- **Expected effect** [H]. Unknown sign; the floor late in training is the likeliest place for a gain.
- **Cost.** Zero code (`SIGMA`, `SIGMA_FLOOR`, `SIGMA_DECAY`, `K`, `INSTANCES`).
- **Risk.** Low. Do not adapt σ online under this noise [38].
- **Deciding test.** σ0 and floor at {0.5×, 1×, 2×}, K ∈ {8, 16}, 192,000 evaluations, seeds 42–44, both lines.

### 2.4 Sample reuse (rank 4)
- **Method.** Two forms:
  - **E clipped passes over each batch** (PPO's clipped surrogate [3]). With tens to hundreds of independent per-group factors, the joint ratio is a product that swings far more than a single token's.
    - Use GSPO's length-normalised plan-level ratio, exp((1/G) Σ_g log(π_new/π_old)) [7, V full: §4.1, Eq. 7].
    - Or use CISPO, which "clips importance sampling weights rather than token updates" [9, V abs].
  - **A small buffer of recent batches, replayed with asymmetric weights.**
    - Off-policy updates "benefit from focusing more on positive rewards than on negative ones" [11, V abs].
    - TOPR's canonical form keeps positives at weight 1 and tapers negatives by IS truncated to [0, 1] [10, V full: §3].
    - SIL replays past actions that beat the current estimate [23, V abs].
- **Evidence.**
  - GSPO: token-level ratios add "high-variance noise ... which accumulates over long sequences and is exacerbated by the clipping mechanism". It concludes that "the unit of optimization objective should match the unit of reward" [7, V full: §3].
  - Once samples are reused, IS without clipping underperformed plain RAFT [14, V full: §5].
  - Augmented Memory: 2 replay rounds were optimal; at 3, mode collapse appeared [17, V full: App. A].
  - Agents trained on growing datasets risk "overfitting to earlier experiences"; resets help [16, V abs].
- **Why it fits** [H].
  - For: rewards are expensive, gradient steps cheap. In a bandit the only off-policy error is the action distribution, known exactly (a Gaussian with known σ).
  - Against: reusing a noisy reward adds no information. Near the noise floor, E passes over a batch act like a larger step on its noise and signal alike.
- **Expected effect** [H].
  - At most what a tuned larger step gives. The plant already defines `lr_1e-4`, `lr_1e-3` and `lr_1e-3_cosine` (audit F6); no ledger heading reports them.
  - If a larger step does not help, reuse probably will not either. Reuse pays most once each reward is a probe [R scan B3].
- **Cost.** Low–moderate: store the batch's states, z and log π_old, then loop E times; EXIT's replay already re-scores buffered targets.
- **Risk.** Moderate: overfitting the noise; collapse at high reuse.
- **Deciding test.** The learning-rate sweep first. Then E ∈ {1, 2, 4} with the plan-level ratio clipped at 1 ± 0.2, at equal evaluations.

### 2.5 Spend evaluations where the signal is (rank 5)
- **Method.** Draw two mirrored plans first. If their rewards differ by less than a threshold set from the measured noise SD, skip the other K − 2. Keep ROOM's prioritisation (built).
- **Evidence.**
  - DAPO over-samples and filters groups whose rewards all tie, because "a zero advantage results in zero policy gradients" [6, V full: §3.2].
  - Reinforce-Rej filters both entirely incorrect and entirely correct groups [14, V abs].
  - Moderate-difficulty selection [13, V abs].
- **Why it fits** [H]. Flat instances, whose plans read alike (as at the chance floor), carry no signal but cost K evaluations; the plant models them with `--flat` [V: plant script]. DAPO pays for the whole group before filtering; a two-plan screen pays 2/K.
- **Expected effect** [H]. It saves (K − 2)/K of the evaluations on flat instances, so the gain is proportional to the flat share; zero on the default plant.
- **Cost.** Low.
- **Risk.** A noisy pair can drop an informative instance.
- **Deciding test.** `--flat` at the measured share, screen on and off, equal evaluations.

### 2.6 Structured low-dimensional exploration (rank 6)
- **Method.** Noise = a per-group i.i.d. part plus a low-dimensional part. The low-dimensional part comes either from Guided ES's covariance (α/n)I + ((1 − α)/k)UUᵀ [41, V full: §3.2] or from token features, as in generalised state-dependent exploration (gSDE) [43, V record]. Active subspaces can also be learned online (ASEBO) [42, V abs].
- **Evidence.** A small subspace gives "a potentially large reduction in variance", and the bias "will never produce an ascent direction" [41, V full: §3.3].
- **Why it fits / expected effect** [H].
  - If the real room lies along a few directions, structured noise reaches it with fewer evaluations. At deep cuts the measured room is parameters bought at equal FLOPs (§471; [R scan] Finding 2).
  - On the current plant, whose tilt is i.i.d. per group, it cannot help.
- **Cost.** Low–moderate.
- **Risk.** Low.
- **Deciding test.** A structured plant (a depth tilt, or the parameters-at-equal-FLOPs direction) beside the current one. Require a gain on the first and no loss on the second.

### 2.7 Network and optimiser hygiene for small-data RL (rank 7)
- **What the literature offers.**
  - SimBa: running input normalisation, a residual block, LayerNorm [45, V abs].
  - BRO: "strong regularization allows for effective scaling of the critic networks" [46, V abs].
  - SimbaV2: hyperspherical normalisation [47, V abs].
  - Resets against the primacy bias [16, V abs].
- **Where it applies** [H].
  - These address capacity, non-stationarity and high replay ratios. The policy's encoder ablations tie (§422) [R scan] and its update ratio is 1, so the expected effect on the policy is about 0.
  - Use them in #2's critic (a residual LayerNorm network with the HL-Gauss loss) and, if #4 raises reuse, add resets.

### 2.8 Not now
- **Neural contextual bandits.**
  - NeuralUCB and NeuralTS prove regret bounds for exploration over arms [48, 49, V abs]. A continuous plan of tens to hundreds of dimensions would need an inner optimiser over actions.
  - Approximate posteriors "successful in the supervised learning setting underperformed in the sequential decision-making scenario" [50, V abs].
  - [H] Exploration is not our bottleneck. If #2 is built, a small ensemble of critics gives Thompson-style screening cheaply.
- **Amortised BBO and learned optimisers.**
  - LES meta-learns an ES update rule [51, V abs].
  - OPEN meta-learns an optimiser for RL that "outperforms or equals traditionally used optimizers" when meta-trained on small sets of environments [52, V abs].
  - PABBO and TAMO are transformer policies that propose the next query from the query history [53, 54, V abs].
  - [H] All need meta-training over many tasks, and the query-based ones read rewards on the target, which is outside the frozen, no-search frame. Our agent is already an amortised optimiser [55, V abs].
- **Best-of-K objectives.**
  - Leader Reward multiplies the best sample's advantage [56, V full: Alg. 2]. On TSP100 (the 100-city travelling salesman problem):
    - the best-of-many gap fell from 0.316 % to 0.104 %;
    - the mean sample worsened, from 7.837 to 7.938 (Table 4);
    - solving once, the gap rose from 2.13 % to 8.52 % [56, V full: §4.2].
  - Poppy [57; R scan] and inference-aware best-of-N fine-tuning [58, V abs] also assume K samples and a selector at deployment.
  - [H] SPECTRA deploys one deterministic plan, so these objectives optimise the wrong quantity.
- **GRPO-family items that do not apply** [H].
  - DAPO's Clip-Higher targets entropy collapse in categorical policies, which a scheduled σ cannot suffer.
  - Dr. GRPO's length bias has no analogue here.

## 3. Recommendation
1. **Step 0: no GPU, before either build** [H].
   - **Capacity.** If not already run, run the plant with `--noise 0` at full length, on both lines. Capture far below 100 % without noise means capacity or optimisation limits the learner; then #7 and the learning-rate sweep rise.
   - **Information ceiling.** On one noisy run per line:
     - log (network, κ, z, r);
     - fit the plant's own model class (per-group quadratic targets with a budget trend) by least squares to the first N evaluations;
     - compare the fitted optimum's d/d0 with the learner's at the same N.

     A large gap means the estimator is the limit: build #1, then #2. A small gap means the evaluations are the limit, and the levers become noise and reward fidelity, not the learner.
   - If audit F6's sweep (learning rate × instances per update × K) has not run, run it together with #3.
2. **First: #1, the weighted-regression update with a KL trust region.** It is the cheapest change. It generalises the only estimator change that came closer than the bundle on every seed (§478; 4 of 5 at FLOPs 0.20 in §479), and its KL bound is what makes several steps per batch safe.
3. **Second: #2, the additive critic as an unbiased control variate.** It is the only candidate that pools all evaluations and gives per-group credit, and in control-variate form a poor critic costs variance, not bias. Build it only if step 0 shows a gap.
4. **Then:** #5 if the measured flat share is large; #4 only if the learning-rate sweep shows that a larger step helps; #6 only with a structured plant.
5. **Scope** [H]. These upgrades support a capacity claim: the learner captures most of a known room. They also prepare for action spaces with more room. With the per-network room at TEST 5k +0.20 (§488), they cannot by themselves lift the frozen agent far above the rule.

## 4. Search log and limits
- **Full texts read in part (16).** V-MPO, AWR, GSPO, DAPO, Dr. GRPO, DeepSeekMath, the Minimalist paper, Leader Reward, the CMA-ES tutorial, Guided ES, PMO, Q-Prop, Augmented Memory, TOPR, Wu et al., and deep symbolic regression. Two tables extracted scrambled (Wu et al. Table 1, Minimalist Table 1); only values confirmed in the running text or the caption are quoted.
- **Venues not verified** [U]: Dr. GRPO, AWR, Augmented Memory, PMO, Poppy, COMA, ASEBO and Stop Regressing, and the year of Symmetric Replay Training. MPO's ICLR 2018 rests on an ICLR listing seen in search results.
- **2026 replay papers** [12, 63] were read at abstract level only.
- **In-house.** Ledger headings read: §469, §473, §475, §478, §479 and §488; §422 and §471 are cited through the 26 Nov scan. No new numbers. The 26 Nov scan was read in §1, §2, §3.2, §3.5 and §3.6.
- **Not found.** No paper applying a V-MPO-style or critic-control-variate learner to a frozen pruning agent turned up in these searches. That is not proof of absence.

## 5. References
1. Kwon et al. POMO: Policy Optimization with Multiple Optima for RL. NeurIPS 2020. arXiv 2010.16011 [V record]
2. Ahmadian et al. Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs. ACL 2024 (Vol. 1, pp. 12248–12267). arXiv 2402.14740 [V page]
3. Schulman et al. Proximal Policy Optimization Algorithms. 2017. arXiv 1707.06347 [V record]
4. Shao et al. DeepSeekMath (introduces GRPO). 2024. arXiv 2402.03300 [V full: §4.2]
5. Liu et al. Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO). 2025, venue [U]. arXiv 2503.20783 [V full: §3.1]
6. Yu et al. DAPO: An Open-Source LLM Reinforcement Learning System at Scale. NeurIPS 2025. arXiv 2503.14476 [V page; full §3.2, §4.1]
7. Zheng et al. Group Sequence Policy Optimization. 2025. arXiv 2507.18071 [V full: §3, §4.1]
8. Hu, Liu, Xu, Shen. REINFORCE++: Stabilizing Critic-Free Policy Optimization with Global Advantage Normalization. 2025. arXiv 2501.03262 [V abs]
9. MiniMax (Chen et al.). MiniMax-M1 (introduces CISPO). 2025. arXiv 2506.13585 [V abs]
10. Le Roux et al. Tapered Off-Policy REINFORCE. 2025. arXiv 2503.14286 [V full: §3]
11. Arnal et al. Asymmetric REINFORCE for off-Policy RL: Balancing positive and negative rewards. 2025. arXiv 2506.20520 [V abs]
12. Arnal et al. Efficient RL Training for LLMs with Experience Replay. 2026. arXiv 2604.08706 [V abs]
13. Sun et al. Improving Data Efficiency for LLM Reinforcement Fine-tuning Through Difficulty-targeted Online Data Selection and Rollout Replay. NeurIPS 2025. arXiv 2506.05316 [V abs]
14. Xiong et al. A Minimalist Approach to LLM Reasoning: from Rejection Sampling to Reinforce. 2025. arXiv 2504.11343 [V full: §3, §5, §5.1]
15. Zhu et al. The Surprising Effectiveness of Negative Reinforcement in LLM Reasoning. NeurIPS 2025. arXiv 2506.01347 [V abs]
16. Nikishin et al. The Primacy Bias in Deep Reinforcement Learning. ICML 2022. arXiv 2205.07802 [V abs]
17. Guo, Schwaller. Augmented Memory: Capitalizing on Experience Replay to Accelerate De Novo Molecular Design. 2023, venue [U]. arXiv 2305.16160 [V abs; full App. A]
18. Gao, Fu, Sun, Coley. Sample Efficiency Matters: A Benchmark for Practical Molecular Optimization. 2022, venue [U]. arXiv 2206.12411 [V full: §3.2, App. B.24]
19. Song et al. V-MPO: On-Policy Maximum a Posteriori Policy Optimization for Discrete and Continuous Control. ICLR 2020. arXiv 1909.12238 [V full: §4, §4.2; venue V mlanthology]
20. Abdolmaleki et al. Maximum a Posteriori Policy Optimisation. ICLR 2018 [R: ICLR listing]. arXiv 1806.06920 [V abs]
21. Peng, Kumar, Zhang, Levine. Advantage-Weighted Regression. 2019, venue [U]. arXiv 1910.00177 [V full: §3.3, App. C]
22. Peters, Schaal. Reinforcement learning by reward-weighted regression for operational space control. ICML 2007. doi:10.1145/1273496.1273590 [V record]
23. Oh, Guo, Singh, Lee. Self-Imitation Learning. ICML 2018 (PMLR 80). arXiv 1806.05635 [V page; abs]
24. Petersen et al. Deep symbolic regression: Recovering mathematical expressions from data via risk-seeking policy gradients. ICLR 2021. arXiv 1912.04871 [V full: §3]
25. Pirnay, Grimm. Self-Improvement for Neural Combinatorial Optimization: Sample without Replacement, but Improvement. TMLR 06/2024. arXiv 2403.15180 [V abs]
26. Xue et al. Advantage Weighted Matching: Aligning RL with Pretraining in Diffusion Models. ICML 2026. arXiv 2509.25050 [V abs]
27. Gu et al. Q-Prop: Sample-Efficient Policy Gradient with An Off-Policy Critic. ICLR 2017. arXiv 1611.02247 [V full: §3.2]
28. Liu et al. Action-dependent Control Variates for Policy Optimization via Stein's Identity. ICLR 2018. arXiv 1710.11198 [V abs]
29. Wu et al. Variance Reduction for Policy Gradient with Action-Dependent Factorized Baselines. ICLR 2018. arXiv 1803.07246 [V full: Table 1]
30. Tucker et al. The Mirage of Action-Dependent Baselines in Reinforcement Learning. ICML 2018. arXiv 1802.10031 [V abs]
31. Foerster et al. Counterfactual Multi-Agent Policy Gradients. 2017, venue [U]. arXiv 1705.08926 [V abs]
32. Kool, van Hoof, Welling. Attention, Learn to Solve Routing Problems! ICLR 2019. arXiv 1803.08475 [V abs]
33. Trabucco, Kumar, Geng, Levine. Conservative Objective Models for Effective Offline Model-Based Optimization. ICML 2021. arXiv 2107.06882 [V abs]
34. Gao, Schulman, Hilton. Scaling Laws for Reward Model Overoptimization. ICML 2023 (PMLR 202). arXiv 2210.10760 [V page; abs]
35. Farebrother et al. Stop Regressing: Training Value Functions via Classification for Scalable Deep RL. 2024, venue [U]. arXiv 2403.03950 [V abs]
36. Yue et al. VAPO: Efficient and Reliable Reinforcement Learning for Advanced Reasoning Tasks. 2025. arXiv 2504.05118 [V abs]
37. He et al. AMC: AutoML for Model Compression and Acceleration on Mobile Devices. ECCV 2018. doi:10.1007/978-3-030-01234-2_48, arXiv 1802.03494 [V record; its DDPG learner R: `LIT_DRL_PRUNING_FIELD_26NOV.md`]
38. Hansen. The CMA Evolution Strategy: A Tutorial. 2016. arXiv 1604.00772 [V full: §2, §4, App. A]
39. Wierstra et al. Natural Evolution Strategies. 2011. arXiv 1106.4487 [V record]
40. Salimans et al. Evolution Strategies as a Scalable Alternative to Reinforcement Learning. 2017. arXiv 1703.03864 [V record; text R scan]
41. Maheswaranathan et al. Guided evolutionary strategies: Augmenting random search with surrogate gradients. ICML 2019. arXiv 1806.10230 [V full: §3.2–3.3]
42. Choromanski et al. From Complexity to Simplicity: Adaptive ES-Active Subspaces for Blackbox Optimization (ASEBO). 2019, venue [U]. arXiv 1903.04268 [V abs]
43. Raffin, Kober, Stulp. Smooth Exploration for Robotic Reinforcement Learning (gSDE). CoRL 2021, PMLR 164. arXiv 2005.05719 [V record]
44. Andrychowicz et al. What Matters In On-Policy Reinforcement Learning? 2020. arXiv 2006.05990 [V record; text R scan]
45. Lee et al. SimBa: Simplicity Bias for Scaling Up Parameters in Deep RL. ICLR 2025. arXiv 2410.09754 [V abs]
46. Nauman et al. Bigger, Regularized, Optimistic (BRO). NeurIPS 2024. arXiv 2405.16158 [V abs]
47. Lee et al. Hyperspherical Normalization for Scalable Deep RL (SimbaV2). ICML 2025. arXiv 2502.15280 [V abs]
48. Zhou, Li, Gu. Neural Contextual Bandits with UCB-based Exploration (NeuralUCB). ICML 2020. arXiv 1911.04462 [V abs]
49. Zhang, Zhou, Li, Gu. Neural Thompson Sampling. ICLR 2021. arXiv 2010.00827 [V abs]
50. Riquelme, Tucker, Snoek. Deep Bayesian Bandits Showdown. ICLR 2018. arXiv 1802.09127 [V abs]
51. Lange et al. Discovering Evolution Strategies via Meta-Black-Box Optimization (LES). ICLR 2023. arXiv 2211.11260 [V abs]
52. Goldie et al. Can Learned Optimization Make Reinforcement Learning Less Difficult? (OPEN). NeurIPS 2024. arXiv 2407.07082 [V abs]
53. Zhang, Huang, Kaski, Martinelli. PABBO: Preferential Amortized Black-Box Optimization. ICLR 2025. arXiv 2503.00924 [V abs]
54. Zhang et al. In-Context Multi-Objective Optimization (TAMO). 2025. arXiv 2512.11114 [V abs]
55. Amos. Tutorial on amortized optimization. Foundations and Trends in ML. arXiv 2202.00665 [V abs]
56. Wang, Cheng, Li, Sun. Leader Reward for POMO-Based Neural Combinatorial Optimization. 2024. arXiv 2405.13947 [V full: Alg. 2, §4.2, Table 4]
57. Grinsztajn et al. Winner Takes It All: Training Performant RL Populations for Combinatorial Optimization (Poppy). 2022, venue [U]. arXiv 2210.03475 [V record; text R scan]
58. Chow et al. Inference-Aware Fine-Tuning for Best-of-N Sampling in Large Language Models. 2024. arXiv 2412.15287 [V abs]
59. Kim, Kim, Ahn, Park. Symmetric Replay Training: Enhancing Sample Efficiency in Deep RL for Combinatorial Optimization. ICML per the arXiv comment (year [U]). arXiv 2306.01276 [V abs]
60. Liao et al. BOPO: Neural Combinatorial Optimization via Best-anchored and Objective-guided Preference Optimization. ICML 2025. arXiv 2503.07580 [V abs]
61. Goudet et al. Black-Box Combinatorial Optimization with Order-Invariant Reinforcement Learning. 2025. arXiv 2510.01824 [V abs]
62. Hoy, Wang, Pan. Matching Accuracy, Different Geometry: Evolution Strategies vs GRPO in LLM Post-Training. COLM 2026. arXiv 2604.01499 [V abs]
63. Wan et al. Buffer Matters: Unleashing the Power of Off-Policy RL in LLM Reasoning (BAPO). 2026. arXiv 2602.20722 [V abs]
