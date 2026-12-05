# SPECTRA: the code, how it changed, and where the per-filter view went

For Dr. Gilad Katz, who asked at the 1:1 of 4 December 2026 for a document of the code itself: what it does, how it changed and why, which directions were examined, adopted and rejected, and when the "trees" (information and decisions at the level of single filters) were lost and only the "forest" (layer and group summaries) remained.

Compiled on 4 December 2026 from the repository's code, its git history and the project documents cited in each section. Updated on 5 December with a second look at the August–October decisions (Sections 3.5 and 5). Repository: `https://github.com/IdoParetsky/SPECTRA-CompressionAgent`, branch `master`. Paths are relative to its root.

**How to read it.**
- "§N" is section N of the results ledger, `docs/paper/RESULTS_LEDGER.md`. Accuracy changes are in points of top-1 accuracy on the TEST half of the test set (5,000 images, "TEST 5k"), with the validation half ("val") and the full 10,000-image test set ("10k") beside them where the ledger gives them; brackets are 95 % bootstrap intervals. Every number is preliminary.
- **[inference]** marks the compiler's reading, not a measurement. Everything else is read from the code, from `git`, or from the document cited.
- Codenames are decoded at first use and kept in parentheses, so that the ledger and the queue (`docs/SITTING_GPU_QUEUE.md`) can be searched for them; `docs/GLOSSARY_CHRONOLOGICAL.md` decodes every one.
- The results themselves are in `docs/paper/SPECTRA_OVERVIEW_FOR_GILAD_4DEC.md` and its companion results history. This document cites results only where they explain a change to the code.

## Contents

1. [Read first](#1-read-first)
2. [The pipeline as it runs today](#2-the-pipeline-as-it-runs-today)
3. [When the trees were lost](#3-when-the-trees-were-lost)
4. [Agent versions, chronologically](#4-agent-versions-chronologically)
5. [Directions examined: adopted, rejected, open](#5-directions-examined-adopted-rejected-open)
6. [What a filter-level redesign would touch](#6-what-a-filter-level-redesign-would-touch)

---

## 1. Read first

**What the code does, end to end.** Given a pretrained CNN and a budget, the fraction κ (kappa) of its parameters or of its FLOPs to keep, SPECTRA:

1. traces the network's *coupled channel groups*: the sets of layers that must lose the same channels together (a residual stream is one group);
2. measures each group's *sensitivity*: the rise in training loss when that group alone is cut to half width;
3. describes every layer as one token of 63 numbers;
4. runs a frozen policy, a small Transformer trained offline on other networks, which outputs one score per group;
5. decodes the scores into integer widths that meet the budget exactly;
6. cuts each group to its width, keeping the channels with the largest L1 norm;
7. fine-tunes the cut network for 100 epochs and reads its accuracy on a TEST half that nothing else reads.

The policy is trained by REINFORCE: for each (network, budget) pair it samples 8 plans and rewards each by a cheap validation read of the cut network, against the mean of the 8. Since 1 December an optional step removes whole residual blocks first. Every comparison rule runs through the same code, so an agent and a rule differ only in step 4.

**The trees-to-forest moment, in three sentences.** Until 11 August 2026 the state carried per-filter statistics (nine moments for every filter, descended from the per-neuron feature maps of the NEON code it was ported from), but the action was always one rate per layer, and that checkout never produced a result. Commit `31fa0b1` of 11 August 2026 replaced the per-filter vectors with 12 layer-level moments plus 7 summary statistics of the filters' L1 norms, on the stated grounds that one token per filter does not scale (a ResNet-50 layer can have 2,048 filters) and that a rate-valued action needs only the shape of the importance distribution. Filter choice came back once, as a question about the action: on 1–6 October a learned filter scorer ranked filters better than L1 but did not recover better (§191, §192, §219), the idea was closed, and since 9 October the agent decides one width per group (since 1 December, optionally, also a share of the cut taken as whole blocks), while which filters die has always been the environment's fixed L1 rule.

**The five most consequential changes.**

| # | When (commit or code tree) | Change | Why | Effect |
|---|---|---|---|---|
| 1 | 11 Aug 2026 (`31fa0b1`) | Real structural cuts on coupled channel groups; a small trainable Transformer over one token per layer instead of a frozen BERT reading the features as text; per-filter vectors replaced by summaries | The inherited code's "compression" was a mask and its fine-tune ran zero epochs (§11); an engineering critique of the design note | Compression became real; the state was fixed at layer resolution, the forest |
| 2 | 29 Sep to 17 Oct (protocol P, recipe G2, `tree_v24`) | Disjoint val and TEST halves; one 100-epoch recovery for every arm, keeping its last epoch; an "honest" change; deterministic recovery | The old validation set had been memorised (§141); earlier finals had restored epoch 1 (§235) | Every later number is comparable across arms |
| 3 | 9 Oct (`tree_v13`) | The step-by-step walk agent (A2C, then PPO) replaced by a plan-as-action contextual bandit: one whole plan per network, decoded to the exact budget | Every walk agent collapsed to one constant cut; its per-step reward could not tell the actions apart (§331) | The first agent that learns: +2.35 over the keep-90 % heuristic (val +2.17, 10k +2.26; §341) |
| 4 | 4 Oct to 17 Nov (v10 state; `tree_v18`, `tree_v20`, `tree_v36`) | The measured group sensitivity entered the state, and the action was anchored to rules: a bounded correction to one rule, then a learned blend of four | Without the sensitivity columns the state cannot imitate the rule (§344); free FLOPs agents sat below it (§357, §361) | Agents reach the strongest rule's level and stop there (§405, §406, §441) |
| 5 | 1–3 Dec (`tree_v44`, `tree_v47`) | Whole residual blocks removed, shallowest first, before the width rule plans the rest | A decision no width-only rule can make | The first rule and frozen agent above the strongest width rule on unseen networks, +1.02 and +0.99 (§492), on thin ResNets only |

**On 4 December** no width-only agent beats the strongest same-pipeline rule; the best tie it, mostly by choosing among rules (§405, §406, §441, §463). The direction set that day, to restore filter-level information and decisions, is mapped onto the code in Section 6.

---

## 2. The pipeline as it runs today

```mermaid
flowchart TD
    IN["Pretrained CNN + budget<br/>keep fraction κ of params or FLOPs"] --> LOAD["2.1 Load network and data<br/>spectra_models_instantiation/, src/utils.py"]
    LOAD --> GROUPS["2.2 Coupled channel groups<br/>src/channel_groups.py, torch.fx"]
    LOAD -.-> DEPTH["2.9 Optional: remove whole residual blocks<br/>src/depth_prune.py"]
    DEPTH -.-> GROUPS
    GROUPS --> SENS["2.4 Group sensitivity and cost<br/>src/group_sensitivity.py"]
    GROUPS --> TOK["2.3 One 63-column token per layer<br/>FeatureExtractors/, src/BERTInputModeler.py"]
    SENS --> TOK
    TOK --> ENC["2.5 Transformer encoder<br/>src/Model/StateEncoder.py"]
    ENC --> POL["2.6 One score per group, plus rule shares<br/>src/plan_agent.py: PlanPolicy"]
    SENS --> RULES["Rules: even cut, sens, sens_cost, threshold<br/>src/alloc_walk.py"]
    POL --> DEC["2.7 Decoder to the exact budget<br/>decode, residual_decode, menu_decode"]
    RULES --> DEC
    DEC --> CUT["2.8 Structural cut, L1 survivors per group<br/>src/pruning.py, src/alloc_walk.py"]
    CUT --> REC["2.10 Recovery, 100 epochs<br/>runner _final_ft, ClassificationHandler"]
    REC --> READ["2.11 Reads: TEST 5k, val, 10k, honest"]
    subgraph TRAIN["Training only: src/plan_trainer.py"]
        SAMP["Sample 8 plans around the mean"] --> MASK["Masked L1 cut + cheap proxy on the val half"]
        MASK --> UPD["REINFORCE with the 8-plan mean as baseline"]
    end
    POL -.-> SAMP
    UPD -.-> POL
```

A run is one call of the runner on one GPU, configured entirely by environment variables named `SPECTRA_*`. The exact variable set of every registered experiment is in its queue row and its job log.

### 2.1 Networks and data

- **Purpose.** Build each pretrained network and its data loaders.
- **Code.** A catalog is a JSON file listing networks: the agents of record train on `configs/database_offline_v6_p5b2.json` (10 networks); the later catalogs of 39 to 88 networks are cluster-side files named in their queue rows. Each entry names an architecture factory in `spectra_models_instantiation/` (for example `thin_res_net.py`, `resnet_chenyaofo.py`, `vgg_depgraph.py`) and a checkpoint, which `src/utils.py` (`load_model_from_script`) builds. `NetworkFeatureExtraction/src/ModelWithRows.py`, inherited from NEON, lists the leaf layers and groups them into "rows" (a layer with its normalisation and activation); rows still index the planned groups.
- **Flags.** `SPECTRA_VAL_FROM_TEST`, `SPECTRA_SPLIT_SEED` (Section 2.11), `SPECTRA_BATCH_SIZE`.

### 2.2 Coupled channel groups

- **Purpose.** Find the layers that must keep the same channel indices, so that a cut can shrink tensors instead of zeroing them.
- **Code.** `src/channel_groups.py`, `build_channel_groups`: a `torch.fx` trace that follows each tensor's channel dimension as segments. A convolution or linear layer opens a segment; normalisation, activation and pooling pass it through; a concatenation joins segments; an element-wise addition merges its operands into one group; a depthwise convolution ties input and output; anything not understood marks the group unprunable. A `ChannelGroup` holds its producers, depthwise convolutions, normalisations and consumers. A light version of DepGraph's dependency graph, used as infrastructure, with no novelty claimed.
- **Flags.** `SPECTRA_PLAN_STRUCTURAL_ONLY` (plan only groups whose cut is exact; written for ShuffleNetV2).

### 2.3 Features and the 63-column token

- **Purpose.** Describe every leaf layer (each convolution, linear layer, normalisation, activation and pooling layer) as one fixed-width vector.
- **Code.** Three extractors in `NetworkFeatureExtraction/src/FeatureExtractors/`, sharing `BaseFE.py` (`MOMENT_NAMES`, `SHAPE_NAMES`, `distribution_shape`): `TopologyFE`, `ActivationsStatisticsFE` (on fixed probe batches, averaged over space first) and `WeightStatisticsFE`. `ModelFeatureExtractor.FeatureExtractor` adds the group costs of `src/action_costs.py`. `src/BERTInputModeler.py` (a historical name: it loads no BERT unless asked) assembles the tokens in `build_base_tokens` and `_build_layer_tokens`. The first 38 columns are z-scored by `src/feature_standardizer.py`, fitted once on the 10-network catalog; the rest are bounded and appended as they are.

| Columns | Width | Content |
|---|---|---|
| Topology | 7 | Layer kind, in and out channels, kernel, stride, padding, groups |
| Activation statistics | 12 | Mean, SD, skewness, kurtosis, min, quartiles, median, max, L1 and L2 norms, 10th percentile of absolute values |
| Weight statistics | 12 | The same twelve, over the layer's whole weight tensor |
| Filter-norm distribution | 7 | Mean, SD, min, quartiles, median and max of the per-filter L1 norms: **the only per-filter information left** |
| Position and structure | 4 | Relative depth, stem flag, coupled flag, normalised width |
| Group cost | 4 | The owning group's share of parameters and of multiply-adds (MACs), its producer count, cuts so far |
| Group sensitivity | 2 | The owning group's sensitivity: log ratio to the network's median, percentile rank |
| Budget | 2 | κ, and a constant 1 inherited from the walk agent |
| Budget type | 1 | 0 for parameters, 1 for FLOPs |
| Inherited slots | 12 | Walk-agent context fixed at the origin's values, and nine zeroed per-action cost slots |

- **Flags.** The plan agent's state is the one the last walk agent (v10) built at the start of an episode, with κ written in. The flags that shape it (`SPECTRA_FORTIFY`, `SPECTRA_BUDGET_IN_STATE`, `SPECTRA_STATE_SLACK`, `SPECTRA_STATE_GROUPCOST`, `SPECTRA_FIXED_TARGET`, `SPECTRA_STATE_SENS`) are pinned from that walk actor's `policy_config.json` (`SPECTRA_ACTOR_CHECKPOINT_PATH`). Ablation: `SPECTRA_STATE_TOKENS=groups`, one token per coupled group.

### 2.4 Group sensitivity

- **Purpose.** The one measured number per group that both the rules and the agent use.
- **Code.** `src/group_sensitivity.py`, `group_sensitivity`: each planned group alone is cut to half width (by L1), with no fine-tune, and the rise in cross-entropy over 4 training batches is recorded, with the parameters or MACs the cut saves. `normalise` turns it into the two state columns. The rules in `src/alloc_walk.py` read the same numbers: `weights` serves the even cut (`uniform`), the sensitivity rule (`sens`), the cost-aware rule (`sens_cost`: loss rise per unit of cost saved) and the keep-streams rule (`inner`); `curve_weights` serves the threshold rule (`sens_thresh`: one global loss threshold on damage curves measured at keeps 0.75, 0.5, 0.25 and 0.1).
- **Flags.** `SPECTRA_SENS_BN_RECAL=8` re-estimates batch-norm (BN) statistics on 8 batches before every probe. With it the threshold rule becomes the *recalibrated threshold rule* (rarF at equal FLOPs), the strongest width rule since 22 November (§448).
- **Note.** A new network needs this measurement, about one forward pass over 4 batches per group, before the agent can plan: the per-network cost of transfer.

### 2.5 The encoder

- **Code.** `src/Model/StateEncoder.py`. `SpectraTokenFront` projects each token (Linear 63→256 and LayerNorm) and adds a layer-type embedding, a sinusoidal position and a learned marker on one token (a remnant of the walk agent, which marked the layer being cut). `SpectraStateEncoder` has 3 pre-norm Transformer layers (width 256, 8 heads, feed-forward 1024; about 2.4 M parameters), plus one learned scalar added to the attention logit of every pair of tokens in the same coupled group, a structural bias in the style of Graphormer.
- **Flags.** `SPECTRA_STATE_ENCODER`: `transformer` (default), `transformer_wide`, `transformer_deep`, `set` (no attention between layers), `mlp`; a frozen BERT (`bert`) and NEON's pipelines (`legacy`) remain as ablations.

### 2.6 The plan agent and its trainer

- **Policy** (`src/plan_agent.py`). `PlanPolicy` is the encoder plus a zero-initialised linear head, one score per token; `forward` averages each group's producer-token scores and centres them across groups, giving μ, one score per group. With a menu of rules, `menu_logits` gives one logit per rule. `MaskedCut` zeroes, on a working copy, the channels the L1 cut would remove, for the reward. `plan_for_env` is the frozen agent at evaluation: one forward pass, no sampling.
- **Trainer** (`src/plan_trainer.py`, `run`). Per instance: draw a catalog network n and κ uniformly in [κ_lo, κ_hi]; sample z_k = μ + σ ε_k for k = 1..8 and decode each to widths; reward r_k = 100 · (val accuracy of the cut network after a proxy − val accuracy of the origin); advantage A_k = r_k − the mean of the 8 (on the FLOPs lines also divided by their SD); loss −Σ_k A_k log N(z_k; μ, σ² I). Adam (lr 3·10⁻⁴, gradient norm clipped at 1.0) steps every 4 instances, and σ falls over the first 60 % of instances. The last iterate is the policy; nothing is selected on val, and nothing reads TEST.
- **Reward proxies.** `cut` (read as cut), `bn<N>` (BN statistics re-estimated on N batches), `fs<S>` (S SGD steps on the masked cut), `ft<E>` (E epochs on the real cut), `pr<S>` (S steps of the final recovery's recipe on the real cut).
- **Flags.** Training: `SPECTRA_PLAN_TRAIN=1` and `SPECTRA_PLAN_` + `K`, `INSTANCES`, `KAPPA`, `PROXY`, `BUDGET`, `RESIDUAL`, `RESIDUAL_ZMAX`, `NORM_ADV`, `MENU`, plus the late-November learner flags (`EMA`, `LR_SCHEDULE`, `MENU_BOUND`, `EXIT`, `WREG`). Evaluation: `SPECTRA_EVAL_POLICY=alloc` with `SPECTRA_ALLOC_KIND=agent` and `SPECTRA_PLAN_AGENT=<policy file>`, or the kind of a rule or comparator (`uniform`, `sens`, `sens_cost`, `sens_thresh`, `lamp`, `global_mag`, `randbest`, `amc`, `fallback`, `widths`), all run by `src/alloc_walk.py`.

### 2.7 The decoder to an exact budget

- **Code** (`src/plan_agent.py`). Three action forms share one bisection:
  - *direct* (`decode`): keep_g = clip(sigmoid(z_g + β), k_min, 1), with k_min = 0.1;
  - *residual* (`residual_decode`): keep_g = clip(c · w_g · exp(zmax · tanh(z_g / zmax)), k_min, 1), with w a rule's weights; z = 0 reproduces the rule, and the trust region (zmax = 0.3) keeps each group within e^±zmax of it;
  - *rule blend* (`menu_decode`): log w_g = Σ_k π_k log ŵ_{k,g} + the residual term, with π = softmax(u) the shares of four rules.

  The scalar β or c is bisected 48 times on an analytic cost model of the widths (`ParamModel`, `FlopModel`), the widths are rounded to integers, and `polish` moves single channels toward the target. At evaluation the plan is decoded 0.02 under the target, no group goes below 2 channels, and `alloc_walk.grid_round_widths` puts the widths on what the cutting routine can reach from its keep rates {1.0, 0.9, 0.8, 0.7, 0.6}. Every quoted arm lands within 0.01 of its target. There is no size term in the reward: the decoder fixes the size, so the agent decides only where to cut.
- **Flags.** `SPECTRA_PLAN_MIN_WIDTH=walk`, `SPECTRA_ALLOC_GRID_ROUND=1`, `SPECTRA_ALLOC_BUDGET` (`params`, `flops`, or `both`: two budgets at once, `src/two_budget.py`, §487).

### 2.8 The structural cut

- **Code** (`src/pruning.py`). `group_importance` scores each channel of a group: each producer's per-filter L1 norms over their own maximum (so a 3×3 convolution cannot outvote a 1×1 shortcut), summed across producers. `select_group_survivors` keeps the top channels. `prune_group_structurally(model_with_rows, group, keep_idx)` rebuilds every producer, normalisation and consumer input slice in one edit, checked by a dummy forward pass; an edit that cannot be expressed is masked and logged, and masked rows are excluded from every result. `NetworkEnv.prune_current_model` and `alloc_walk.cut_to` call these with `importance="l1"`.
- **The division of labour, in the module's own words:** "The DRL *agent* only chooses a compression *rate* for the current layer. Which channels die is an environment decision, shared by the learned policy and by the greedy/random baselines."
- **Flags.** `SPECTRA_FILTER_IMPORTANCE` (default `l1`; also `l2`, `svd`, `fpgm`, `bn_scale`, `taylor`, `random`), `SPECTRA_CUT_RANK=random` (random survivors at the same widths), `SPECTRA_FORTIFY` (among other guards: never cut the first convolution of a plain VGG-style network).

### 2.9 Block removal

- **Code** (`src/depth_prune.py`, 1 December). `removable_blocks` finds the residual blocks with an identity shortcut (the BasicBlocks of the thin and akamaster ResNets, MobileNetV2's residual inverted blocks; never a stage-entry block, a VGG layer or a DenseNet layer). `remove_blocks` replaces them with `nn.Identity()`; `lesion_scores` measures the loss rise when one block alone is removed; `apply` runs once per network before the width plan, so the width rule then plans the reduced network to the same total FLOPs.
- **Flags.** `SPECTRA_DEPTH_SHARE=<s>` (the share of the FLOPs cut taken as whole blocks), `SPECTRA_DEPTH_SCORE` (`lesion`, or `shallow` for shallowest first, §492), `SPECTRA_DEPTH_BLOCKS=<list>`. FLOPs budgets only.
- **The depth-aware agent is not in `src/`.** It is a linear softmax over three shares (none, 0.25, 0.50) on 14 network-level features read before recovery, trained by REINFORCE inside a cluster-side script (`s2dec_dag_read.py`) whose hash is stamped in its queue row (§486, §492).

### 2.10 Recovery

- **Code.** The runner's `_final_ft` (`a2c_agent_reinforce_runner.py`) fine-tunes each candidate, and the unpruned origin as a control, with `ClassificationHandler.train_model` (`src/ModelHandlers/ClassificationHandler.py`).
- **The recipe of record (G2).** SGD, momentum 0.9, weight decay 5·10⁻⁴; lr 0.1 cosine-annealed to 0 over 100 epochs; batch 256; GPU crop and flip; fp32; gradient norm clipped at 1.0; the last epoch kept. ImageNet uses the published 90-epoch flow.
- **Flags.** `SPECTRA_EVAL_FINAL_FT_EPOCHS=100`, `SPECTRA_EVAL_FINAL_FT_LR=0.1`, `SPECTRA_EVAL_FINAL_FT_BATCH=256`, `SPECTRA_EVAL_FINAL_FT_SELECT=last`, `SPECTRA_EVAL_FINAL_FT_CUDA_GRAPH=1`, `SPECTRA_FT_AUG_GPU=1`, `SPECTRA_EVAL_FINAL_FT_ORIGIN=1` (the origin control), `SPECTRA_EVAL_FT_DETERMINISTIC=1`. The code's own defaults (lr 0.01, batch 128, keep the lowest-loss epoch) are not the recipe of record and must be overridden.

### 2.11 Splits and reads

The 10,000-image test split of each CIFAR dataset is divided once, by a fixed permutation (seed 0), into a validation half and a TEST half (`SPECTRA_VAL_FROM_TEST=1`, in `src/utils.py`). Training rewards and every selection read only val. Four changes are reported, in points: **TEST** (TEST-half accuracy after recovery minus the origin's before it), **val** (the same on the other half), **10k** (both halves) and **honest** (TEST minus the origin control's own change under the same recovery, which lifts the unpruned CIFAR-10 networks by about +0.4 to +1.4 points). Seeds are 42–46 in the final tables. Every experiment is registered in `docs/SITTING_GPU_QUEUE.md` before any GPU time, with its comparators and a verdict rule, usually above, level or below at ±0.3 points.

### 2.12 The runner, the flags and the code trees

`a2c_agent_reinforce_runner.py` is the entry point (`main`, then `evaluate_model`): per network it runs the plan trainer or the plan-following evaluation, then the recovery and the reads. The walk agent (`src/A2C_Agent_Reinforce.py`, `src/NetworkEnv.py`) is kept as history. `src/fortify.py` (about 2,600 lines) holds most flags and the evaluation contract.

Two conventions shape the history. Every new feature enters behind a flag that is off by default, and with the flag off the code behaves byte-identically to the previous version (tests check this). Experiments run from frozen copies on the cluster, `scratch_audit/tree_vNN`, each the previous tree plus one listed change. The repository has 1,350 commits, 615 of them in October 2026 and 365 in November.

| Tree | What it added | First read |
|---|---|---|
| `tree_v10` | The last walk agent: a fixed target per episode, sensitivity columns in the state | 4 Oct |
| `tree_v13` | The plan-as-action agent (commit `8426630`) | 9 Oct, §341 |
| `tree_v17` to `tree_v20` | Width floor; residual on a rule; grid rounding; trust region | 10–11 Oct, §357–§365 |
| `tree_v24` | Deterministic recovery | 17 Oct, §397 |
| `tree_v36` | The rule-blending agent | 17 Nov, §441 |
| `tree_v42`, `tree_v43` | The learner audit's fixes; the `pr<S>` reward | 26–28 Nov, §473, §481 |
| `tree_v44`, `tree_v45`, `tree_v47` | Block removal; two budgets at once; shallowest-first order | 1–3 Dec, §484, §487, §492 |

---

## 3. When the trees were lost

The critique of 4 December: the agent sees only summaries per layer (the forest) and decides one keep fraction per group, leaving the choice of filters to a fixed L1 rule, while the original design also called for filter-level resolution (the trees), as NEON had. The record shows the trees went in two steps, from the state on 11 August and from the action on 1–6 October, and that the action never had filter resolution in the first place.

**Filter-level information and decisions, by period.**

| Period | Filter-level information in the state | Action | Which filters go | Source |
|---|---|---|---|---|
| NEON's code, 2020–2022 (dense networks) | Per-neuron feature maps (NEON's extractor was a separate submodule, not in this history) | One rate per layer | None chosen: the layer is redrawn at random at its new size, or masked by L1 | `src/NetworkEnv.py` at `b97fb33` |
| Port to SPECTRA, Dec 2024 | Per-filter maps of 8 statistics, padded to 1,000 filters and 10 layers | One rate per layer | L1 mask | `0aca315` |
| 2025 to 8 Aug 2026 | 9 moments per filter, flattened per layer, written as text into a frozen BERT truncated at 512 word pieces | One rate per layer | L1 mask; the fine-tune never ran (§11) | `ecefe78` |
| From 11 Aug 2026 | 7 summaries of the per-filter L1 norms per layer | One rate per layer (in some walk versions with a ranking criterion) | L1 group vote, structural cut | `31fa0b1` |
| 1–6 Oct 2026 | Unchanged | A filter-selection agent considered, tested as a scorer, closed | L1 kept | §188, §191, §192, §219 |
| From 9 Oct 2026 | Unchanged | One width per group, for the whole network at once | L1 | `tree_v13` |
| From 1 Dec 2026 | Unchanged | Plus a share of the cut taken as whole blocks | L1 inside groups; blocks shallowest first | §484, §492 |

### 3.1 What existed before

- **NEON.** This repository's history begins with NEON's own code (2020–2022). In `src/NetworkEnv.py` at commit `b97fb33`, `step(action)` documents the action as "compression rate": the default path builds a new, smaller, randomly initialised layer, and the alternative masks output neurons by L1 (`prune.ln_structured`). Even in NEON the agent read per-neuron maps and chose a size, never neurons.
- **The December 2024 port** (commit `0aca315`). `WeightStatisticsFE` built per-neuron maps (mean, SD, skewness, kurtosis, min, max, L1 and L2 of every neuron or filter), padded to 1,000 neurons and 10 layers, marked "TODO: To be overridden via BERT mechanism".
- **The design note** "Extending BERT Input Mechanisms for Representing CNN Architectures in DRL-Based Pruning Frameworks" (not in the repository) listed one token per filter as its optional implementation A.2, as `docs/BERT_INPUT_CRITIQUE.md` §4 describes it.
- **The code of 2025 to 8 August 2026** (commit `ecefe78`). `WeightStatisticsFE` computed nine moments for every filter and flattened them into one vector per layer. `BERTInputModeler` wrote the target layer's numbers, a `[SEP]`, and every layer's numbers as one text string into a frozen `bert-base-uncased` with `max_length=512, truncation=True`. [inference] A layer with more than a few dozen filters fills that window by itself, so most per-filter numbers, and the whole-network segment, never reached the encoder.
- **That checkout never ran end to end.** Its prune zeroed weights but left shapes unchanged, and its fine-tune loop was `range(0)` (§11). No ledgered result was ever produced with per-filter features.

### 3.2 The removal: 11 August 2026, commit `31fa0b1`

- **The commit.** `31fa0b1`, 11 August 2026, 09:45 Israel time, "Add structured logging and results gathering; SLURM batch workflow". Its message ends: "Also lands the BERT-input critique implementation: trainable SpectraStateEncoder as the default state encoder, entity markers, channel-group attention bias, quantile statistics, database-wide feature standardisation and per-action cost features." Among its 56 files it added `src/channel_groups.py`, `src/pruning.py`, the critique and the briefing; its message credits an AI coding assistant as co-author ("Co-authored-by: Cursor").
- **The lines removed** from `WeightStatisticsFE.extract_feature_map`: "Flatten each neuron/filter into a 1D row for per-neuron stats", "Compute stats per neuron/filter", "Flatten into single vector per layer". The lines added summarise `l1_per_filter` with `distribution_shape` and append the layer-level moments.
- **The docstring since then** (`WeightStatisticsFE.py`): "Earlier drafts flattened nine moments *per filter* into a variable-length vector, then summarised with mean/std. Per-filter tokens do not scale (critique §4)".
- **The briefing.** `docs/THESIS_INSTRUCTOR_BRIEFING.md`, written for the next meeting with Gilad, item 4: "Drop per-filter tokens; use distribution shape". Its table of expensive operations adds, for per-filter tokens: "Do not reintroduce without a hierarchical budget". The written record of the 18 August meeting (`docs/paper/GILAD_DIRECTIVES_18AUG.md`) does not mention the briefing, BERT or per-filter tokens.
- **Unchanged since.** `git diff 31fa0b1 HEAD` shows no change to `WeightStatisticsFE.py` or `BaseFE.py`. The word "per-filter" does not occur in the ledger: no experiment has compared a per-filter state with the summary state.

### 3.3 The stated reasons

From `docs/BERT_INPUT_CRITIQUE.md` §4, "Per-filter tokens do not scale, and are probably answering the wrong question":
- **Scale.** "A ResNet-50 layer can hold 2048 filters, so a single layer would exceed any reasonable sequence budget, and the cost grows with exactly the architectures the thesis targets."
- **The action is a rate.** "What determines a good rate is the shape of the filter-importance distribution — if importance is concentrated in a few filters the layer tolerates aggressive pruning; if it is uniform it does not. That is a property of the distribution, not of individual filters, and it is captured by a handful of order statistics."

[inference] The decision was made by argument, during an engineering overhaul, before this pipeline had produced any measurement. It was reasonable for a rate-valued action, and it was never tested against the alternative.

### 3.4 What replaced it

Each layer's weight features became 12 moments of the whole weight tensor (mean, SD, skewness, kurtosis, min, quartiles, median, max, L1 and L2 norms, 10th percentile of absolute values) plus 7 shape statistics of the per-filter L1 norms (mean, SD, min, quartiles, median, max). With topology (7) and activation moments (12), that makes 38 statistics per layer: the "about 30 summary statistics per layer" of the meeting. Everything added to the token since is per group or per network: the group's cost (from the September walk agents), its sensitivity (v10, 4 October), the budget and its type.

### 3.5 Filter choice, examined and closed (1–6 October)

On 1 October Gilad asked whether a second agent should decide *which* filters to cut (`docs/paper/GILAD_DIRECTIVES_18AUG.md`, update of 1 October; design and literature in `docs/paper/FILTER_SELECTION_NAP_DESIGN.md`). The project first measured whether the choice of filters matters once the allocation is fixed, with probes read on val, never TEST rows.

| Step | Question | Result | § |
|---|---|---|---|
| Ranking actions in the walk agents (v2b, v3, V4; 13–28 Sep) | Let the agent pick a criterion (L1, FPGM, SVD, BN scale) per layer | Every frozen walk read as a copy of the mild heuristic | §80, §95, §102, §137 |
| S0, selection headroom | At a fixed keep of 0.6 per group, how much does the choice of filters change accuracy after 0 to 40 epochs of fine-tune? | Large differences with no fine-tune; once fine-tuned, no criterion beats L1 beyond noise, and a single-channel ablation oracle's masks end below L1 (−0.55, −0.30, −0.71) | §188, re-read in §191 |
| S1, a learned scorer (codename `nap_f`) | Can a scorer fitted on other networks rank filters like that oracle? | Yes: within-group Kendall τ +0.57 to +0.66 on held-out networks, against +0.17 to +0.42 for the best hand criterion | §191 |
| S2 | Does the better ranking recover better? | No: learned − L1 after 40 epochs +0.21 (MobileNetV2 ×0.5) and −0.87 (ResNet-56, CIFAR-100), the registered HARM call | §192 |
| S0 at keep 0.35 | The same at a deep cut on DepGraph's ResNet-56 | After 40 epochs learned − L1 −0.42 (HARM), random − L1 −2.09 | §219 |

- **Closure.** On 3 October the design note recorded: "SPECTRA keeps the L1 group vote; the agent stays an allocation agent; S3, the selection agent, is closed." §219 (6 October) confirmed it: "Keep L1."
- **Later checks at the agent's own widths, after the 100-epoch recovery.** L1 channels against random channels at the parameter agent's widths: +0.13 at params 0.45 (val +0.02, 10k +0.07) and +0.23 at 0.25 (val +0.24, 10k +0.24), called RANK-SAME (§398). The same architectures trained from scratch with matched compute end level with the inherited weights (§394).
- **Second look (5 December).** S2's harm call (§192) tested a supervised imitator of a single-channel oracle at a 40-epoch recovery after each cut, not the selection agent S3, whose reinforcement-learning design was never built. The design note's reopening condition, a reward read after batch-norm re-estimation, was met when bn8 became the reward in mid-October (§378–§383). With a short recovery the choice of filters matters and FPGM is the bar (§499–§501), so the question is open again.

### 3.6 Consequences

- **The agent cannot choose filters.** Its action is one score per group (`PlanPolicy.forward` averages token scores into group scores), decoded to integer widths.
- **It never has.** NEON's action was a rate; the walk agents' was a rate, in some versions with a ranking criterion; the plan agent's is a width per group; the depth agent's is a share. The survivors are L1's, in training (`MaskedCut.cut` calls `select_group_survivors` with `mode="l1"`) and at evaluation (`alloc_walk.cut_to` with `importance="l1"`).
- **The filter detail left** is 7 numbers per layer; the per-group sensitivity, measured by a half-width L1 cut, prices the L1 choice only.
- **What the forest carries.** The sensitivity columns: with them the state and encoder imitate the sensitivity rule's plan on held-out networks at Spearman ρ +0.872, without them at +0.446 to +0.586 (§344). An agent given only the rules' own inputs ties the Transformer except on one network (§422, §426).
- [inference] **Two regimes.** Filter choice mattered with no or very short fine-tuning and at deep cuts (§188, §219), which is where the agent's training reward is read (a raw cut, a BN re-estimate or 32 SGD steps). It barely mattered after the long recovery that every quoted result uses (§398). A filter-level choice could therefore change what the agent learns from even where it barely changes the quoted result. This has not been measured.

---

## 4. Agent versions, chronologically

```mermaid
flowchart LR
    A["Aug<br/>A2C walk"] --> B["13-28 Sep<br/>PPO walks v2 to V8"]
    B --> C["4 Oct<br/>v10 walk"]
    C --> D["9 Oct<br/>plan-as-action bandit"]
    D --> E["10-11 Oct<br/>residual + trust region"]
    E --> F["17 Oct<br/>agents of record"]
    F --> G["17 Nov<br/>rule-blending agent"]
    G --> H["20 Nov<br/>final agent frozen"]
    H --> I["26 Nov-3 Dec<br/>learner and reward"]
    I --> J["1-3 Dec<br/>depth-aware agent"]
```

Two names were used twice. October's T0, T1 and T2 are agents; from 15 November, T0, T1 and T2 are steps of the transfer program. The walk-era "C2" (a NEON-reward retry, read on 4 October) is unrelated to C2-RT (the retrain of 28 November).

### 4.1 The walk era (August to 8 October)

**Design.** An episode visited a network's prunable layers in order, usually twice. At each layer the agent chose a keep rate (first from {1.0, 0.9, 0.8}, finally from {identity, 0.9, 0.8, 0.7, 0.6}), in some versions with a ranking criterion; the environment cut that layer's group, fine-tuned the whole network for a few epochs and returned a reward (NEON's, later variants). The learner was A2C, then PPO. The yardstick was the *mild heuristic*: keep 90 % of every group, on the same walk.

**Versions.** Results are on the thin ResNet-56 at width 4 (r56-w4: 4, 8 and 16 channels per stage), as accuracy change at fraction of parameters kept. Rows before §141 used the old protocol, whose validation set the networks had memorised.

| Version (codename) | Dates | What changed | Why | Result | Status |
|---|---|---|---|---|---|
| A2C walk agent (v1) | 11 Aug to 13 Sep | Real cuts; Transformer state; actions {1.0, 0.9, 0.8}; NEON's reward; a whole-network fine-tune after each cut | NEON moved to CNNs | Inside the 10-point tolerance on similar and unlike CIFAR-10 families, but r56-w4 missed (−15.9, −16.2, −17.2 at 70 % parameters; §3–§6). The 13 September audit found every trained policy uniform over the legal actions: its argmax was a fixed rate, equal to mild (§76) | Rejected |
| v2 (v2a, v2b, v2c), PPO | 13 Sep | PPO; accuracy slack and progress in the state; each group cut once per pass. v2b adds (rate, L1 or FPGM) actions; v2c uses NEON's raw reward | Fix §76's uniform policies | v2a: −7.0 at 0.930 kept against mild's −7.1 at 0.923, "cloned mild keep" (§90) | Rejected |
| v3, ranking menus | 16 Sep | A choice of FPGM, SVD or BN-scale ranking; 24-network catalog | Pick a criterion | FPGM arm −6.8 at 0.923, against mild's −6.6 at 0.923 (§95; §97, §107 alike) | Rejected |
| V4, factored head | 17–18 Sep | Rate and ranking as two decisions | Action branching | −6.9 at 0.923 (§102) | Rejected |
| V5 / P8 (no agent) | 18–30 Sep | NEON's layer replacement on a CNN group (redraw the layer at random, train only it) | NEON's recovery | Every arm killed: worse than keeping the survivors and fine-tuning the whole network (§156, §163, §176–§187) | Rejected |
| V6, in-band linear reward | 20–22 Sep | Legal cuts and misses scored one to one | The cube-root reward made "keep 90 %" safe | −7.1 at 0.756 (§111, §123). The encoder is read (wiping the features changes 38–53 % of actions; §123), yet it picks 0.9 at every free decision (§339) | Rejected |
| V7 and V8: area probe, Budget + STOP, group tokens | 24–28 Sep | Snapshots chosen by an area score; an action priced in network cost, with STOP; one token per coupled group | Better snapshots and actions | Area train −6.8 at 0.923 (§136). The Budget + STOP freeze took the largest budget at every cut and never stopped (§197, §200). Group tokens tie layer tokens (§344) | Rejected |
| Stage-4 and the NEON-raw retry (C2) | 29 Sep to early Oct | The area train under clean validation and an augmented fine-tune; NEON's raw reward again | After the memorised-validation finding (§141) | Neither beats mild by the registered bar (§193, §198, §218); both cut at 0.8 at every free decision (§200) | Rejected |
| v10 | 4–10 Oct | A sampled target size per episode, as in AMC; reward = per-step val change toward it; sensitivity and group-cost columns; 5 rates | Give the agent the rule's input and a fixed size | At 0.600 kept, −5.28 against mild's −5.1: −0.18, "FLAT"; it cuts at 0.9 only (§248) | Rejected; its state kept |

**Why they collapsed** (§331, a read-only decomposition of v10's training: 207 episodes, 14,703 steps):
- At least half of a step's reward variance was read noise, and the action explained about 1 % of it.
- Allocation is a deferred trade: sparing a sensitive layer earns nothing now, and its cost appears tens of steps later, beyond the critic's effective horizon.
- Each step paid for a fine-tune, so only about 20 episodes per network were possible.
- The policy settled on one constant action: the share of 0.9 cuts rose from 0.38 to 0.73 and its entropy fell from 1.47 to about 0.45, while the sensitivity rule, whose input was in the state, beat mild by about four points on the same return (§259).
- Hence Ido's decision of 8 October (§332): A/B tests run over such a policy are uninformative, not failed.

### 4.2 The plan era: the first agents (9–17 October)

**Design.** One decision per (network, budget): a plan for every group at once, decoded to the exact budget and scored by one reward, with the mean of 8 sampled plans as baseline and no critic (Section 2.6). The *prior* is the rule fixed in advance per budget type: the cost-aware rule at equal parameters, the floored FLOPs rule (`sens_F`: the sensitivity rule planned against FLOPs, with the width floor) at equal FLOPs (§355, §357). The *fragile network*, the thin ResNet-20 at width 8 on CIFAR-100, decides most pooled tails.

| Agent (codename) | Date, tree | What changed | Why | Result | Status |
|---|---|---|---|---|---|
| T0 | 9 Oct, `tree_v13` | Plan-as-action agent on one network (r56-w4); direct action; raw-cut reward; parameter budget | §331 | LEARNS: +2.35 over mild (val +2.17, 10k +2.26); +0.11 over the sensitivity rule, keeping 1.24–1.37× its FLOPs (§341) | Adopted (the formulation) |
| T0-bn | 9 Oct | T0 with a reward read after BN re-estimation (bn32) | EagleEye's proxy | Learns, but ends 0.47 below T0 (§341) | Set aside |
| T1 | 9–10 Oct | Trained on the 10-network catalog, 12,000 instances | Transfer | Held-out r56-w4: +2.20 over mild (val +2.20, 10k +2.20). DepGraph's ResNet-56: +0.96 over the even cut (val +0.54, 10k +0.75); +0.12 and +0.28 over the sensitivity rule (§346) | Adopted (parameter line) |
| T1-C | 11 Oct | Plus 8 CIFAR-100 networks | Breadth | Neutral (§356) | Rejected |
| T0-F, T0-F2 | 10 Oct | FLOPs budget; then the 2-channel width floor in every plan | The FLOPs axis | T0-F's plans asked for widths the cut cannot reach (§350). With the floor: +0.51 over mild, −0.57 below the FLOPs rule (§357) | Floor adopted |
| TM | 10 Oct | One agent for both budget types, told by a flag | Generality | −0.52 below T1 at equal parameters; −0.66 below mild at equal FLOPs (§360) | Rejected |
| T2-F | 10 Oct, `tree_v18` | Residual: a learned correction on the FLOPs rule's plan | Start at the rule | −1.89 below the rule on held-out r56-w4 (§361) | Superseded |
| T3-F | 11 Oct | Plus advantages divided by their SD per instance (NORM_ADV) | Weigh instances equally | −1.54; +0.44 over T2-F, no measurable effect (§364) | Kept on FLOPs lines |
| T4-F | 11 Oct, `tree_v20` | Plus the trust region, zmax 0.3 | Keep the correction small | +1.07 over T3-F, −0.47 below the rule on r56-w4 (§365); level with the rule on the nine-network pools (§366, §371) | FLOPs agent of record (17 Oct) |
| T5-floor, T5-deep, T5-bn | 13–14 Oct | One change each to T1's line: keep floor 0.25; κ from 0.25; the bn8 reward | T1 was below the prior at params 0.35 (−0.42, §374), collapsing on the fragile network | −0.35, −0.46 and +0.03 against the prior at 0.35; only bn8 removes the collapse (+0.45 over T1) (§376–§378) | bn8 carried forward |
| T6-bn, T6-fs | 14–15 Oct, `tree_v21` | Deep range κ 0.25–0.85 with bn8, or with 32 SGD steps (fs32) | Rewards closer to recovery | Both level with the prior at 0.35 and 0.25. The reward helps: +0.65 and +1.43 (bn8), +0.70 and +1.76 (fs32) over T5-deep (§383, §387) | T6-fs: parameter agent of record (17 Oct) |
| T7-C, T8-fs | 15–17 Oct | CIFAR-100 networks in the catalog | Breadth | T7-C helps at 25 % (§389). With fs32 the two changes do not add up: −0.57 below T6-fs at 25 % (§400) | Rejected |
| ENS-T6BN | 15 Oct | Average three seeds' scores into one agent | Stability | −0.11, the same; the collapse remains (−3.61 on the fragile network) (§386) | Rejected |
| FINAL | 17–19 Oct, `tree_v24` | Both agents of record against their priors, nine held-out networks, 5 seeds, deterministic recovery | The paper's tables | Parameters: +0.05, +0.29, +0.24, −0.22 at 60, 45, 35, 25 % kept (val +0.16, +0.23, +0.36, −0.22; 10k +0.10, +0.26, +0.30, −0.22) (§406). FLOPs: −0.16 at 60 % (val −0.20, 10k −0.18) and −0.16 at 45 % (val −0.08, 10k −0.12) (§405). All level | Record |

### 4.3 Probing the agents of record (17 October to 14 November)

| Study (codename) | What changed | Why | Result | Status |
|---|---|---|---|---|
| D5X (one-epoch agent, ft1w) | T6-fs warm-started and trained on κ 0.10–0.50 with a one-epoch fine-tune reward | Deep budgets | Level with the rule at every depth; +1.52 over T6-fs at 15 %, mostly the fragile network; the promotion rule did not fire (§414, §417) | Rejected |
| D9 | Catalogs of 1, 3 or 5 networks | Data or method? | One is not enough; 3 or 5 match 10 at 45 % (§415) | Reported |
| T9-fs | Training range 10–85 % from scratch | Deep budgets | Below T6-fs at four of five depths (−0.33 to −0.55) (§421) | Rejected |
| ENC, M12 | Encoder 8× larger; a per-group model with no attention; only the rule's own inputs | How much model is needed | Larger: level (−0.19, +0.57). No attention: level at 45 % (+0.02), −0.34 at 25 %. Rule inputs only: level except on the fragile network, −0.40 on new architectures at 15 % (§422, §426) | Transformer kept |
| HOLDOUT (hof, hop), HOC | Agents trained with no CIFAR-10, no plain ResNet and no VGG | Clean transfer | FLOPs agent: the same as T4-F (−0.04; val −0.13, 10k −0.09). Parameter agent: −0.51 and −0.70 below T6-fs, −0.59 below the rule at 25 % (§420, §429) | Reported |
| FB (validation fallback) | Plan with the agent and with the rule; keep the plan with the better one-epoch val | Safety net | Removes the collapse (+0.58 on the fragile network at 25 %); level elsewhere; 28 other validation judges no better (§409, §410, §432) | A labelled variant, not the agent |
| TS (two stages) | Plan to 50 %, recover 30 epochs, re-measure, plan to 25 % | Re-planning | +0.30 over one-shot, carried by the fragile network; the other eight −0.06 (§411) | Rejected |
| D8 (accuracy-limit mode) | Bisect each network's size to a val accuracy limit, as NEON's tolerance did | NEON's preference | The same size as the rule (§423) | Reported |
| DEEP, DEEP-F | Budgets below the training ranges | Coverage | Parameter agent −0.86 at 15 % (val −1.01); FLOPs agent level down to 15 % (§413, §416) | Reported |
| XFER-W1, LIT-C, BENCH, IMN | New architectures; literature points; harder datasets; ImageNet | Transfer map | New architectures −0.32 at 45 % (§407); level at nine of ten literature points (§408) and at four of six harder points (§418); ImageNet within 0.2, one seed (§427–§430) | Record |
| RAND-BEST | Per-network random search: the best of 100 random plans, scored by the agent's own reward | Is the agent more than a search? | The agent is +0.51 [+0.16, +0.91] above it at 45 % (§396). Random channels and scratch training: Section 3.5 | Reported |

### 4.4 The transfer program, rule blending and the final agent (15–25 November)

| Agent or study (codename) | What changed | Why | Result | Status |
|---|---|---|---|---|
| T1 of 15 November | The residual FLOPs agent trained on 39 networks of ten families, read on 13 held-out CIFAR-100 networks where better plans exist ("room") | A test where learning can show | −0.17 [−0.73, +0.39] against the FLOPs rule (val −0.16, 10k −0.16), level; −0.89 [−1.32, −0.48] against the threshold rule (§440) | Superseded |
| MENU (m1f, the rule-blending agent) | A learned blend of four rules (the FLOPs rule, the even cut, the cost-aware and threshold rules) plus the trust-region correction; `tree_v36` | The bounded residual could not reach better rules' plans | +0.73 [+0.22, +1.23] against the FLOPs rule (val +0.85, 10k +0.79), level by the registered test; +0.00 [−0.32, +0.44] against the threshold rule (val −0.06, 10k −0.03), on which it puts 67–84 % of its weight (§441) | Adopted: the final agent's line |
| T2 of 15 November (folds) | T1's line retrained with one group of families withheld per fold | Family transfer | Withholding a family costs −0.35 [−0.55, −0.13] (val −0.16, 10k −0.26) (§445) | Reported |
| ENV, PICK, KD | A wider menu (LAMP, global magnitude); a one-epoch pick among seven plans; distillation during recovery | Next-stage options | The wider menu passed its screen narrowly; the pick and distillation were dropped (§442–§444) | Wider menu open |
| FINAL-SW (the final agent) | m1f's line trained only on 49 networks of seven less-known families (SW: the families' roles swapped), frozen by checksum on 20 November | A once-only read on 38 fresh checkpoints of the benchmarked families (the sealed set) | The sealed read is registered and held | Open |
| RAR, AGT-RAR2, FIN-RAR | The rules' measurement with BN statistics re-estimated; then the agents given the same measurement | A better measurement | rarF against the threshold rule: +0.46 at equal FLOPs, keeping 17–32 % more parameters; −0.93 at equal parameters (§448, §451). m1f with it: +0.02 [−0.32, +0.40] against rarF (val −0.24, 10k −0.11), level (§463). The final agent: −0.52 [−1.08, +0.18] (val −0.85, 10k −0.68), all at FLOPs 0.20; it plays the threshold rule in 7 % of its plans, m1f in 72 % (§464) | rarF became the strongest rule |
| SZH-1, SZH-2 (size head) | A second output choosing each network's size, scored by accuracy plus a price on size (Gilad's equilibrium idea of 23 November) | How far to prune | Room exists, +1.85 [+1.10, +3.09] utility points (§466), but the learned head is −0.59 [−1.16, −0.03] against copying the nearest training network's size (§468) | Rejected |
| AMC-C2 | AMC's per-network reinforcement-learning search, run in our pipeline | Comparator | The final agent is +0.97 (FLOPs 0.45) and +6.60 (0.20) above it, and the threshold rule about as far (§469) | Reported |

### 4.5 The learner and the reward (26 November to 3 December)

A *planted reward* is a synthetic reward whose best plan is known; it tests the learner on the CPU, with no TEST read.

| Study (codename) | What changed | Why | Result | Status |
|---|---|---|---|---|
| AGENT-V2 | A CPU audit of the training machinery on a planted reward | Is the learner the bottleneck? | Current settings come 11 % closer to the planted plan (residual line), none closer (blending line); every update is clipped; the blend's preferred rule is set by the seed. Fixes (averaged weights, cosine learning rate, a bounded blend head with an entropy bonus) come 26–33 % closer (§473) | Fixes adopted (`hec_kp`) |
| AGENT-V2-LONG | The upgraded learner at full training length | Same | Captures 72–76 % (residual) and 64–72 % (blending) of the planted improvement, short of the 75 % bar on every seed (§475) | Diagnostic |
| EXIT | Expert iteration: search per instance, then train the policy to copy the search's result | Sample efficiency | Not better: 1.092 and 0.994 times the current learner's distance (§478) | Rejected |
| DEEP-IMIT | Copy each instance's best plans, with deep training budgets | Deep budgets | Closer on 4 of 5 seeds (ratio 0.774); the rule required all 5 (§479) | Rejected, narrowly |
| SAMENET | A policy-gradient search trained on the target network itself | Ido's same-network idea | +0.469 [+0.031, +0.895] over one run of the rule (val +0.640, 10k +0.554), but +0.005 [−0.443, +0.444] over the best of 24 runs of the rule: the gain is selection (§480) | Rejected |
| C2-RT (C2-PR, C2-CUT) | The final agent retrained with rarF's measurement, the upgraded learner and a reward read after 125 steps of the real recovery (`pr125`) | Align the reward with the result | −1.819 [−4.228, −0.135] against rarF (val −2.158, 10k −1.988): behind (§481) | Rejected |
| DPK, UNI | The same recipe on T1's catalog; m1f's line on 88 networks | Catalog | −0.327 (val −0.592, 10k −0.460) and −0.117 (val −0.384, 10k −0.251) against rarF (§483, §485) | Rejected |
| WREG | A weighted-regression update with a trust region (MPO and V-MPO style) | A better optimiser | 1.35× and 1.36× the current learner's distance; without reward noise the current learner ends only 0.02–0.03 closer (§494) | Rejected |
| FAMROOM | A per-network choice against a rule keyed on the network's family, on recorded runs | Room to learn? | +0.20 [+0.06, +0.36] (val +0.23, 10k +0.22), under the +0.30 bar (§488) | Reported |

### 4.6 Depth (1–4 December)

| Study (codename) | What changed | Why | Result | Status |
|---|---|---|---|---|
| DEPTH | Remove whole residual blocks (lesion order) for a share of the FLOPs cut; rarF narrows the rest; `tree_v44` | The width floor forbids emptying a block | As one fixed share, level (−0.017 at FLOPs 0.20; val +0.272, 10k +0.128): thin ResNets gain, MobileNetV2 loses; a per-network choice has room (§484) | Adopted as a screen |
| DEPTH-AG | The depth-aware agent: a linear softmax over {none, 0.25, 0.50} on 14 features, trained on 26 networks | Choose the share per network | +0.845 [−0.420, +2.604] against rarF (val +1.121, 10k +0.983), level; equal to a rule keyed on block type (§486) | Superseded by DAG-S |
| WBLK | Which blocks to remove | Block order | No per-network room; shallowest first beats the lesion order by +1.029 [+0.393, +1.720] (val +0.569, 10k +0.799) (§490) | Shallowest first adopted |
| COMBO | A family rule over every measured option | Combine small gains | +1.071 [+0.320, +2.013] over rarF (val +1.112, 10k +1.091), all of it depth (§491) | Led to DRULE |
| DCONF: DRULE and DAG-S | The depth rule fixed in advance (DRULE: half the cut as blocks, shallowest first, on identity-residual networks) and the depth-aware agent with that order (DAG-S), on 12 unseen networks; `tree_v47` | Confirmation | Against rarF: DRULE +1.020 [+0.242, +1.908] (val +0.880, 10k +0.950); DAG-S +0.994 [+0.252, +1.832] (val +0.856, 10k +0.925); DAG-S − DRULE −0.026, the agent learned the rule (§492) | Adopted, thin networks |
| DRUN | GPU speed at equal FLOPs | Depth against width | Depth plans run 1.27× faster at batch 256 and 1.33× at batch 1 (§493) | Reported |
| TWO-B | A FLOPs budget and a parameter budget at once, agent and rule tilted alike; `tree_v45` | Ido's two-knob idea | −0.145 [−0.434, +0.225] (val −0.107, 10k −0.126), level (§487) | Tool kept |
| DGATE | Gate depth on the val change measured right after the cut | Avoid depth's losses | Worse than the block-type rule (−0.468, reported) (§489) | Rejected |
| DLIT | Half the cut as blocks at Table 1's published points | Does depth help at the literature points? | Behind at all three points on DepGraph's ResNet-56: −0.43 (val −0.36, 10k −0.40), −1.74 (−1.67, −1.70), −1.70 (−1.44, −1.57). ResNet-110: level at FLOPs 0.48 (−0.07), behind at 0.40 (−0.37) (queue row DLIT, 4 Dec; §495) | A thin-network effect |

### 4.7 The filter level (4 December, after the meeting)

| Study (codename) | What changed | Why | Result | Status |
|---|---|---|---|---|
| FILT | `SPECTRA_CUT_IMPORTANCE=<l2, fpgm, bn_scale, random>` (commit 0ec5336, `tree_v48`): every cut of an evaluation ranks a group's channels by that criterion instead of L1; the strongest rule's widths unchanged | Does which filters are cut matter after the 100-epoch recovery? | Random −0.68 against L1 (CHOICE-MATTERS); the best criterion per network, picked on val, +0.16 [+0.02, +0.33] (OPEN) (§496) | L1 kept |
| WCOND | Depth only where the first residual stage has at most 10 channels (fitted on val on the training networks), on 24 networks never used | The width condition §495 asked for | No call: the rule alone cannot reach FLOPs 0.20 on 3-channel networks; beside, depth +1.37 at widths 3–9 and +0.24 at 11–15, and a confound with the checkpoint family (§498) | Open |
| LATADD | A standalone GPU timing script: per-layer latency tables against measured whole-network latency | Is a latency table rule exact on our GPU, or is there room for a learned latency model? | The table orders equal-FLOPs networks correctly in 11 of 12 cells; FLOPs at chance (§497, MIXED) | No agent step on latency |
| FSHORT | The same criteria with the final fine-tune cut to 1 or 5 epochs | Does selection matter more when recovery is short? | Yes: the best known criterion per network beats L1 by +5.91 (1 epoch) and +0.63 (5 epochs); at 5 epochs FPGM alone +0.57 (§499) | FPGM is the bar at short recovery |
| FSEL | `SPECTRA_CUT_IMPORTANCE=taylor` (first-order scores on training batches) and `measured` (the loss rise when one group channel is zeroed where every layer reads it), commit e9df423, `tree_v49` | Gilad's filter-level direction: selectors that read data | Behind FPGM at 5 epochs (Taylor −2.19, measured −1.67) and below L1 (§500) | Kept as tools, default off |
| RSEL | `SPECTRA_CUT_IMPORTANCE=redundancy` (commit 30bed05, `tree_v50`): per group, greedy removal of the channel the others predict best, on the activations the next layer reads | A data-driven form of the redundancy FPGM captures | Behind FPGM at 5 epochs over two seeds (−1.62) and below L1 (§501) | Kept as a tool, default off |

---

## 5. Directions examined: adopted, rejected, open

| Direction | Status | Evidence |
|---|---|---|
| Structural cuts on torch.fx coupled groups, instead of masks | Adopted (11 Aug) | §11 |
| A small trainable Transformer over per-layer tokens, instead of a frozen BERT | Adopted (11 Aug) | §11, §16, §344 |
| Layer summaries instead of per-filter vectors in the state | Adopted (11 Aug), never tested against the alternative | Section 3 |
| Keep the surviving filters and fine-tune the whole network, instead of NEON's layer replacement | Adopted | §156, §163, §176–§187 |
| The L1 group vote for which filters survive | Adopted; no existing criterion beats it at the strongest rule's widths (§496) | §188, §191, §192, §219, §398, §496 |
| One plan per network (contextual bandit), instead of a step-by-step walk | Adopted (9 Oct) | §331, §341 |
| The group sensitivity in the state | Adopted (4 Oct) | §344 |
| An exact-budget decoder, with no size term in the reward | Adopted (9 Oct) | Section 2.7 |
| The width floor and grid rounding: only arms the cut can realise | Adopted (10–11 Oct) | §346, §352, §357, §362 |
| A residual on the rule with a trust region, at equal FLOPs | Adopted (11 Oct) | §361, §364, §365 |
| Rewards closer to recovery at deep budgets (bn8, fs32) | Adopted (14–15 Oct) | §378, §383, §387 |
| One 100-epoch recovery for every arm, keeping the last epoch | Adopted (8–10 Oct) | §235, §330, §348 |
| Disjoint val and TEST halves, the honest change, deterministic recovery | Adopted (29 Sep to 17 Oct) | §141, §330, §397, §401 |
| Blending four rules | Adopted (17 Nov) | §441 |
| The recalibrated measurement, for the rule and for the agent | Adopted (22–24 Nov) | §448, §463 |
| The validation fallback, as a labelled variant | Adopted (19 Oct) | §409 |
| Removing half the cut as whole blocks, shallowest first, on identity-residual networks | Adopted (3 Dec), thin networks only | §490, §492, §495 |
| Walk agents with per-step rewards (v1 to v10) | Rejected | §76, §248, §331 |
| A ranking criterion, or a factored rate-and-ranking head, as the agent's action | Rejected | §95, §97, §102, §107, §137 |
| A learned filter scorer, and a second agent for filter selection (S3) | Rejected (3–6 Oct); reopened as a question on 5 Dec, because the closure tested a supervised imitator, not the selection agent (Section 3.5) | §191, §192, §219 |
| NEON's layer replacement on CNN groups; a PCA-generated replacement layer | Rejected | §127, §156–§187 |
| A cost-denominated action with STOP | Rejected | §135, §200 |
| One agent for both budget types; an unbounded residual | Rejected | §360, §361 |
| A higher keep floor; a deeper training range; longer training; seed ensembles; larger or smaller encoders | Rejected | §376, §377, §386, §388, §421, §422, §426 |
| Two-stage re-planning; a learned size head | Rejected | §411, §468 |
| Expert iteration, imitation of the best plans, weighted regression | Rejected | §478, §479, §494 |
| A retrain on a reward read after a short real recovery (`pr125`) | Rejected | §481 |
| Larger catalogs (CIFAR-100 added to the 32-step line; 88 networks) | Rejected | §400, §485 |
| A per-network pick among seven plans; distillation during recovery | Rejected | §443, §444 |
| Predicting the recovered result from cut-time or early-training signals, including NAPJ, our own implementation of NAP2-v2-style features as a plan judge (ranks plans at Kendall τ +0.490, against +0.518 for the short recovery's own val read) | Rejected | §454, §461, §476, §477 |
| Gating depth on the val change right after the cut | Rejected | §489 |
| Filter-level information and decisions (the 4 December direction) | Open | no ledger section yet |
| A wider menu (LAMP, global magnitude) with network-level features | Open | §442 |
| A width condition for depth (thin against standard width) | Open | §492, §495 |
| A NEON-style accuracy-tolerance agent that chooses how far to prune | Open, with little room above a common size per dataset on the labels on file (+0.50 ceiling, §504) | §423, §467, §468, §504 |
| Iterative (multi-shot) cuts with short recoveries between them | Open | §411; the walk era |
| The sealed once-only read of the final agent | Registered, held | queue row SEALED |
| Keeping the residual streams whole (`inner`) in the rule menu | Open (5 Dec): dropped on a recipe-confounded comparison, never in a later menu | §162, §321, §372 |
| Least-squares compensation of the reading layer, as a recovery step or a cheap reward | As a recovery step, re-tested 5 Dec: level with plain L1 at 5 epochs (−0.37 [−1.29, +0.49]), −3.12 on WRN-16-4 at FLOPs 0.20; not adopted. As a cheap reward, still untested | §126, §503 |
| A search control with no RL (CEM); the walk with a rule-relative reward | Planned 8 Oct, never run | `docs/LEARNING_PROGRAM_OCT8.md` §3 |
| Pretraining the encoder on many networks (the BERT paper's idea) | Never tried | §16, §344, §422 |
| A finer damage curve for the threshold rule (`SPECTRA_ALLOC_CURVE_KEEPS`, twelve keeps instead of four) | Rejected (5 Dec): OPEN, +0.13 [−0.10, +0.36], val +0.04; the four-keep rule stays the bar | §502 |
| The field's cheap recovery steps for a short recovery: a per-batch cosine (`SPECTRA_EVAL_FINAL_FT_SCHEDULE=warmcos`), BN re-estimation after each cut (`SPECTRA_FT_BN_RECAL`), distillation (`SPECTRA_EVAL_FINAL_FT_KD`), with FPGM survivors | Rejected as a way to shorten recovery (5 Dec): together −0.43 [−2.20, +1.04] over L1 at 5 epochs, a share of −0.07 of the gap to 100 epochs (GAP-SMALL). The per-batch cosine is adopted for every short recovery: the default never lowered the rate in a 1-epoch recovery (+15.38 at 1 epoch) | §503 |
| A chooser learned across networks for each network's size under a price and for its depth share (the 5 Dec core-model scan's first option) | Rejected as a flagship (5 Dec): all four calls LEVEL; size +0.21 over a common size per dataset, whose per-network room is +0.50; depth −0.13 against the width-conditioned depth rule, room +0.11 | §504 |

---

## 6. What a filter-level redesign would touch

The 4 December direction (overview, Section 0, point 8) names three elements: statistics at the network, layer and filter levels at once; filter-level cut decisions beyond the L1 rule, possibly ranked across layers jointly; and, later, gentle iterative cuts. This section lists, for each part of the pipeline, where the code fixes today's resolution and what it already offers. It recommends nothing.

| Part | Where | Today | Fixed at layer or group resolution | Already available |
|---|---|---|---|---|
| Filter statistics | `WeightStatisticsFE.extract_feature_map`; `BaseFE.distribution_shape` | `l1_per_filter` is computed for every filter, then reduced to 7 numbers | The reduction; one fixed-width vector per layer | `BaseFE.compute_moments_batch` still returns the 12 moments of every filter, "for callers that still need a per-row view (e.g. diagnostics)" |
| Tokens and scaling | `BERTInputModeler.build_base_tokens`, `_build_layer_tokens` (`TOKEN_BASE_DIM = 38`); `FeatureStandardizer`; `state_dump.layout` | One 63-column token per leaf module | Width constants; a standardizer fitted per column; `layout` raises when widths do not add up | `src/group_tokens.py` shows how another token unit plugs in |
| State contract | `plan_agent.state_contract`, `check_contract`; the walk actor's `policy_config.json` | Every saved policy is tied to the 63-column layout | A new layout loads no existing policy | The check names every difference |
| Encoder | `SpectraStateEncoder`, `SpectraTokenFront` | Full self-attention over one token per leaf module, with a per-group coupling bias | Sequence length is the number of leaf modules (about 330 on ResNet-110; tested to 700, critique §2); one token per filter multiplies it by the layers' widths | The `set` and `mlp` variants; the briefing's condition, "a hierarchical budget" |
| Action head | `PlanPolicy.forward(state, token_mask, token_k, n_groups)`; `sample_scores`, `log_prob` | One score per group, averaged from its layer tokens | No output exists per channel | `sample_scores` and `log_prob` take a score vector of any length |
| Decoder | `decode`, `residual_decode`, `menu_decode`, `polish`; `ParamModel`, `FlopModel` | An integer width per group, at the exact budget | Costs depend on widths only, never on which channels survive | Bisection works on any cost monotone in the widths |
| Cut in training | `MaskedCut.cut` → `select_group_survivors(group, rate, mode="l1")` | L1 survivors | `mode="l1"` is hard-coded | `remask` keeps a short fine-tune on the cut |
| Cut at evaluation | `alloc_walk.cut_to(..., importance="l1")`; `pruning.group_importance` | The L1 group vote | The ranking is set by a flag, not by the plan | `prune_group_structurally(model_with_rows, group, keep_idx)` accepts any index set; `SPECTRA_FILTER_IMPORTANCE` offers seven criteria |
| Ranking across layers | `alloc_walk` kinds `global_mag`, `lamp` | One threshold over all groups' channel scores | Inside a group the survivors are still the L1 order, so these rules set widths only | Screened in ENV (§442) |
| Measurement | `group_sensitivity.group_sensitivity`; `alloc_walk.curve_weights` | One number per group (damage curves at 4 keeps for the threshold rule) | Per group, at a half-width L1 cut | Per-channel measurement only in the probes: `scripts/selection_probe.py` (S0, with a single-channel ablation oracle), `scripts/selection_scorer_s1.py`, `scripts/selection_probe_s2.py` |
| Iterative cuts | `NetworkEnv.step`; `SPECTRA_EVAL_SAVE_FINAL`, `SPECTRA_EVAL_ORIGIN_FROM` | One-shot plan per network | — | The walk environment (cut, fine-tune, re-measure per step) is still in the code; two chained stages ran in TS (§411) |
| Training cost | `NetInstance.reward` and the proxies | About 1 s per instance with the raw cut, about 48 s with `pr125` | — | Resumable trains (`SPECTRA_PLAN_STATE`) |

**Measured facts that bear on a redesign.**
- **After the 100-epoch recovery, at moderate budgets, the choice of filters barely matters.** At the agent's widths L1 channels beat random ones by +0.13 and +0.23 (§398); a learned ranking did not recover better than L1 (§192, §219). Even allocation matters little there: at the field's standard points the rules beat the even cut by only +0.01 to +0.60 (§408).
- **Before recovery, and at deep cuts, it matters.** S0 found large differences with no fine-tune (§188, re-read in §191); at keep 0.35 random channels lost 2.09 to L1 even after 40 epochs (§219). The agent's training reward is read in this regime.
- **At the strongest rule's widths, on networks never used, the choice matters but L1 is hard to beat** (§496, 4 Dec). Random filters lose 0.68 [−1.29, −0.12] to L1 (val −0.59, 10k −0.63); L2 is level (+0.13), FPGM a little below (−0.15) and BN scale as bad as random (−0.68). The best of the five per network, picked on val, gains +0.16 [+0.02, +0.33] (OPEN). The flag behind it, `SPECTRA_CUT_IMPORTANCE` (commit 0ec5336, default off), is the first filter-level change to the cut at evaluation.
- **In today's representation the measured sensitivity carries the allocation**; the other features add little (§344, §422, §426).
- **Room above the strongest rule** is concentrated on thin networks, at deep budgets and on CIFAR-100 (§436, §437, §492).
- **No ledger section has compared a filter-level state or action with the current one.**
