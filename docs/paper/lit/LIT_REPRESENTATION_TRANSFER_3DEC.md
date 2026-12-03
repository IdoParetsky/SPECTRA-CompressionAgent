# Representation, transfer and generic pruning policies: what could let a frozen agent beat a family-keyed rule (literature scan, 3 Dec 2026)

Compiled 3 Dec 2026 (IST) by the spectra-literature subagent under Ido's GO of 3 Dec. Read-only except this file: no git, no cluster, no torch.

**Question.** SPECTRA's frozen agent ties the strongest hand-written rule on held-out networks. Which work in four avenues (architecture encoders, weight-spectrum signals, generic or meta-learned pruning policies, non-RL amortised search) could give it information about a network that a rule keyed on the network's family cannot use?

**How sources were read.** 61 arXiv records through the arXiv API (title, authors, dates, comments, journal reference, abstract); 8 full texts in the parts named in §6; proceedings and catalogue pages (NeurIPS, PMLR, Crossref, mlanthology); Semantic Scholar's lists of papers citing AlphaPruning and the graph-metanetwork pruner; 23 web searches. In-house: ledger `## NNN.` headings only, `src/Model/StateEncoder.py`, `NetworkFeatureExtraction/src/FeatureExtractors/WeightStatisticsFE.py`, and a grep of `src/`.

**Labels.** [V] read at the source this session ("full" = the sections named; "abs" = abstract or catalogue record). [R] secondary: a ledger heading (§N), an earlier scan in this repo (file named), or a search-engine summary I could not open. [H] my inference. [U] not verified. [c] my arithmetic. Other papers' numbers are on their own benchmarks; none is a SPECTRA result.

**Plain names.** *Family rule*: for each network, the plan that is best on the other architectures of its family (§488). *Threshold rule*: the strongest hand-written rule (one loss-rise threshold over per-group sensitivity curves, with batch-norm recalibration). *Information test*: the zero-GPU test defined in §5. *Standard read*: 9 held-out CIFAR-100 networks × 2 budgets × 3 seeds = 54 recoveries, about 36 GPU-h at ResNet-56 cost; a 2-epoch probe costs about 3.1 GPU-min per plan [R: `LIT_DRL_SOTA_FOR_SPECTRA_26NOV.md` conventions]. Acronyms: RL = reinforcement learning; NAS = neural architecture search (NB101, NB301 = the NAS-Bench-101 and -301 benchmarks); DAG = directed acyclic graph (the computation graph); GNN = graph neural network (GCN = graph convolutional network); SVD = singular value decomposition; MACs = multiply-accumulate operations; ZCP = zero-cost proxy (a score from one or a few minibatches, no training); ESD = empirical spectral density (the distribution of a weight matrix's squared singular values); HT-SR = heavy-tailed self-regularization; BN = batch normalization; LLM = large language model; GFlowNet = generative flow network.

**In-house frame [R: ledger headings].**
- *Room over the family rule* (§488): the best of four agent-free plans per network, picked on the other seed's val, beats the family rule by TEST 5k +0.20 [+0.06, +0.36] (val +0.23 [+0.10, +0.38], 10k +0.22; 104 network × budget cells), under the registered +0.30 in every slice (NO-ROOM). DenseNet-40, the one family with no peer, carries about a third; without it TEST 5k +0.12 (val +0.16, 10k +0.14).
- *Room over the threshold rule* (§471): TEST 5k +0.19 [+0.06, +0.35] (val +0.25, 10k +0.22); TEST 5k +0.60 [+0.16, +1.11] at FLOPs 0.20 on CIFAR-100 (val +0.64, 10k +0.62), mostly DenseNet-40 and the VGG-BNs, where the better plan keeps about twice the parameters at equal FLOPs.
- *Cut-time information* (§454): a predictor on sizes, the cut's val change, width profiles and network facts ranks equal-size plans at Kendall τ +0.081 against the 100-epoch TEST 5k outcome; the cut alone +0.156, a 2-epoch recovery +0.518, a replicate run +0.545.
- *Encoders* (§344, §422, §426): a random-init encoder imitates the rule's plan as well as the trained one (ρ +0.841 against +0.801, a tie); arms without the sensitivity channels reach only +0.446 to +0.586; size and input ablations mostly tie.
- *Transfer* (§445): withholding a family costs the FLOPs agent TEST 5k −0.35 [−0.55, −0.13] (val −0.16, 10k −0.26) at FLOPs 0.45.
- *The state* [V code]: one token per layer of hand-made features, a learned layer-type embedding, sinusoidal positions over the token index, and a learned bias for tokens of the same coupling group (`SpectraTokenFront.embed_tokens`). The weight features are moments of each weight tensor plus shape statistics of its per-filter L1 norms (`NetworkFeatureExtraction/src/FeatureExtractors/WeightStatisticsFE.py`); no singular-value feature is in the state. SVD appears only as a channel criterion (`src/pruning.py`) and in the NAP2-v2 judge's activation features (`src/ft_nap.py`).

**Not repeated here [R].** Heavy-tail allocation as a candidate rule and frozen-generic prior art: `LIT_ALTERNATIVES_21NOV.md` §6, §11. Graph Transformers, weight-space networks, graph hypernetworks, diffusion policies: `LIT_DRL_SOTA_FOR_SPECTRA_26NOV.md` §3.3 (C1–C3) and F6. A GFlowNet proposer over rule widths: `LIT_GILAD_DRL_PAPERS_26NOV.md` (U3). LLM-agent controllers: `LIT_DRL_PRUNING_FIELD_26NOV.md` §G.

---

## 0. Findings first

1. **The bound sits in the actions, not the encoder** [R, H]. On today's four agent-free plans, a perfect per-network choice gains TEST 5k +0.20 (val +0.23) over the family rule (§488). Every representation idea below is capped by that. On sealed families the family rule has no peers and falls back to a global rule, so the cap becomes §471's room over the threshold rule (TEST 5k +0.19, val +0.25).
2. **Topology encoders separate families, not members of a family** [V, H]. The NAS encoders (GATES, TA-GATES, PINAT, NAR-Former, FlowerFormer, FGP) learn to rank architectures inside one search space, from tens to thousands of labelled ones (72 to 3,645 in FlowerFormer's settings) [V]. Members of a SPECTRA family differ in depth and width, which the tokens already carry. On a residual chain almost every pair of layers is joined by a directed path, so FlowerFormer's flow mask is nearly all ones [H]. These encoders address the family cost (§445) and the peerless family, not the within-family room.
3. **With few labelled networks, measured encodings carry the signal** [V]. In FLAN, a ZCP vector lifts Kendall τ from 0.146 to 0.397 on ENAS with 5 % of the labels, but only from 0.823 to 0.831 on NAS-Bench-101 with 10 % [12]. SPECTRA's measured channel, sensitivity, is what imitation needs (§344) [R]. Per-layer ZCPs would be weaker proxies of that same quantity [H]. The measured channels the rule does not use are weight spectra and joint-cut interactions [H].
4. **Spectral shape metrics are the one data-free signal documented to separate models within an architecture series, with three caveats** [V]. They fail when depths are pooled (a Simpson's paradox [21]). A matrix's aspect ratio biases them [24], and width multipliers move exactly that axis. They can be arbitrary under function-preserving re-randomisation (NeurIPS 2026 negative result [25]). No structured-CNN pruning use was found. AlphaPruning's gains are all "without fine-tuning", and OWL "significantly underperforms" on vision models "due to the lack of outlier features" [23].
5. **A frozen allocation policy trained on many CNN families and applied to unseen ones: still none found** [V]. The closest:
   - the graph-metanetwork pruner, which transfers only between ResNet-56 and ResNet-110 [29];
   - CrossGMN (Oct 2026), which predicts a smaller network's weights for a given target architecture [30];
   - DSA, a symbolic allocation function searched on LLaMA-1-7B and applied "without conducting additional searches" to other LLM families [31].
6. **Where a frozen learned algorithm beat a strong rule on held-out cases, its training distribution covered them densely** [V]. VeLO beat learning-rate-tuned Adam on all 83 of its benchmark tasks after about four thousand TPU-months of meta-training [35]. It fell behind beyond about 500M parameters, beyond 200K steps (it was meta-trained on 20K or fewer) and on RL. SPECTRA trains on 39 to 88 networks (§483, §485) [R].
7. **GFlowNets and diffusion change the search machinery, not the information** [V, H]. No GFlowNet or diffusion model for pruning masks or allocations was found. Order-preserving GFlowNets learn from the order of a cheap proxy alone [43], which suits SPECTRA's noisy probes. Any sampler that reads rewards on the target is still search.
8. **LLM agents now prune CNNs, so a reviewer may ask for one** [V abs, H]. AgenticPruner reports ResNet-50 at 1.77G MACs with 77.04 % (+0.91 against its baseline) [53]. ProfilingAgent reports an "about 1% drop" on ImageNet-1K [54]. Both loop per target. A one-prompt, zero-search LLM allocation is the fair comparator for a frozen agent.

---

## 1. Avenue 1: architecture encoders (NAS predictors, model-representation learning)

| # | Work | Mechanism | Needs | Reported gain | Reading for SPECTRA |
|---|---|---|---|---|---|
| A1 | GATES (ECCV 2020) [1]; TA-GATES (NeurIPS 2022) [2]; BRP-NAS (NeurIPS 2020) [4] | Operations modelled as transformations of the information flowing through the DAG; TA-GATES updates operation embeddings over steps "analogous to its training"; BRP-NAS trains a GCN predictor on binary relations between models | Labelled (architecture, accuracy) pairs inside one search space | Better predictors and more sample-efficient NAS within a space [V abs] | The ancestors of flow-aware encoding; cell spaces only, no cross-family test |
| A2 | arch2vec (NeurIPS 2020) [3]; GENNAPE (AAAI 2023) [5] with its SDM 2023 predecessor [6]; FGP (NeurIPS 2025) [7] | Self-supervised pretraining of the encoder: a graph autoencoder; contrastive learning on computation graphs of primitive operators; reconstruction of a "flow surrogate" | Unlabelled architectures, then few labels | Pretraining without accuracies "considerably improve[s]" search [3]; GENNAPE, pretrained on NAS-Bench-101, transfers to NAS-Bench-201/301, MobileNet and ResNet families "under no or minimum fine-tuning" [5]; FGP: Precision@1% up to +106 % over the same encoder trained only on labels [7] [V abs] | The cheapest way to give the encoder structure that the RL signal does not: 39–88 labelled networks [R], but token sequences for thousands |
| A3 | PINAT (AAAI 2023) [8]; NAR-Former (CVPR 2023) [9]; NAR-Former V2 (NeurIPS 2023) [10] | A Transformer over a tokenised network; a Laplacian positional encoding (PINAT); GNN-style inductive aggregation inside attention, "enabling Transformer to generalize better when encountering unseen architecture" (V2) | Labels (accuracy, latency) | PINAT outperforms prior predictors on six search spaces [V abs] | SPECTRA's encoder already has this shape; what it lacks is graph-derived positions |
| A4 | FlowerFormer (CVPR 2024) [11] | Message passing forward then backward along topological generations; global attention only "between nodes connected by at least one path" | 1–50 % of NAS-Bench-101's 7,290 training architectures; a margin ranking loss | Best Kendall τ in every setting of Table 2 (claimed margin "up to 4.38%"); trains in 58 s against NAR-Former's 278 s; no transfer to an unseen search space tested [V full: §3.3, §4, Table 6] | The mask bites only on branches (downsample shortcuts, ShuffleNet splits, DenseNet concatenation) [H] |
| A5 | FLAN (ICML 2024) [12]; NAS-Bench-Suite-Zero (NeurIPS 2022) [13] | Structural, learned and score-based (ZCP) encodings; "unified encodings" across search spaces | Labels; ZCPs cost a few minibatches per network | ZCPs help most with few labels: τ 0.537 → 0.656 (NB301, 1 %), 0.146 → 0.397 (ENAS, 5 %), 0.823 → 0.831 (NB101, 10 %). With 16 target samples, transfer beats training from scratch on 128 (ENAS→DARTS 0.567 against 0.514), but few-shot fine-tuning can hurt (PNAS→NASNet 0.334 zero-shot, 0.227 at 4 samples) [V full: Tables 2, 5]. All 13 ZCPs in surrogates: "up to 42%" better prediction [13, V abs] | Measured encodings carry the signal when labelled networks are few, SPECTRA's regime |
| A6 | SANE (ICML 2024) [16]; Graph Metanetworks (ICLR 2024) [17]; neural graphs (ICLR 2024) [18] | Encoders that read trained weights: SANE embeds a network as a sequence of weight tokens; GMN and neural graphs process the parameter graph, equivariant to neuron permutations, across architectures | Zoos of trained checkpoints; SANE is self-supervised | On 2,800 heterogeneous CIFAR-10 CNNs, a neural-graph Transformer predicts accuracy at τ 0.817 against 0.719 for weight statistics [R: 26 Nov scan, C2]; SANE "matches or exceeds" prior results, "particularly in initialization for new tasks and larger ResNet architectures" [V abs] | The only encoders that see the trained state, which is what differs between two members of a family |

**Two cautions** [V abs].
- A drop-in study of message-passing layers on 11 datasets of network graphs [15]: the choice "changes results substantially"; the best choice "depends on graph size, training-set size and regression objective"; classical layers (GEN, k-GNN, PNA) "match or exceed attention-based layers on small architecture graphs at lower cost".
- TG-NAS [14]: existing ZCPs are "frequently outperformed by simple metrics like parameter count or FLOPs".

**Replace or augment the token sequence?** Augment it [H]. SPECTRA's encoder is already a tokenised Transformer with a Graphormer-style group bias (A3's design). The evidence for a pure GNN over the DAG depends on scale and data [15]. With few labels, measured features dominate [12].

**What it would change.**
- State: DAG-depth (topological-generation) positions in place of token-index positions; a path-mask or DAG-distance attention bias; optionally a frozen pretrained embedding appended to each token.
- Training: a self-supervised pretext before RL, either masked-token or flow-surrogate reconstruction on the token sequences of many unlabelled networks.
- Actions and rules: unchanged.

**Cost** [H]. Positions and masks are a module change. Pretraining on token sequences takes GPU-hours on the cluster. Weight-space encoders need a zoo, from public CIFAR checkpoints or self-trained ones, and GPU-days.

**Risk.**
- A tie, as in every encoder ablation so far (§344, §422, §426) [R].
- Topology alone cannot see training-state differences within a family [H].

**Cheapest deciding test.**
- The imitation probe of §344 with families held out, comparing token-index positions, DAG-depth positions and the path mask. It decides by whether the withheld-family gap shrinks, takes a few GPU-h and needs no RL [R: 26 Nov scan, C1].
- The information test (§5) with structural descriptors.

---

## 2. Avenue 2: weight-spectrum signals (HT-SR) and outlier-based allocation

| # | Work | Mechanism | Needs | Reported result | Reading for SPECTRA |
|---|---|---|---|---|---|
| B1 | Martin & Mahoney (SDM 2020) [19]; Martin, Peng & Mahoney (Nature Communications 2021) [20] | Fit a power law to each layer's ESD; a weighted average of the exponents (α̂) measures capacity | Weights only | Over 50 pretrained ImageNet models, α̂ "correlates very well" with accuracy within each series (VGG16…VGG19, ResNet10…ResNet152) [19]; power-law metrics are "quantitatively better at discriminating among series of well-trained models with a given architecture" than norm metrics [20] [V abs] | Within-series discrimination is the per-network information a family key lacks |
| B2 | Martin & Mahoney, contest post-mortem (2021) [21] | Splits α̂ into a scale part and a shape part | — | Shape metrics "perform well on each subpartition of the data, when hyperparameters are varied for models of a given depth, but can perform poorly overall when models with varying depths are aggregated" [V abs] | Compare within a depth, or normalise; never pool raw α across depths |
| B3 | TempBalance (NeurIPS 2023) [22] | Per-layer learning rates set from HT-SR metrics | Weights during training | ResNets, VGGs and WideResNets on CIFAR-10/100, SVHN and TinyImageNet: "significantly outperforms ordinary SGD and carefully-tuned spectral norm regularization" [V abs] | Per-layer α in CIFAR CNNs carries a signal one can act on |
| B4 | AlphaPruning (NeurIPS 2024) [23] | Per-block PL_Alpha_Hill (a Hill estimate of the tail exponent) mapped linearly to sparsity between two bounds, rescaled to the global target; heavier-tailed blocks are pruned less | Weights only; one SVD per matrix (462 s on one GPU for LLaMA-7B) | LLaMA-7B at 70 % with SparseGPT: 18.54 perplexity against 32.54 for a layer-wise error-thresholding allocation (App. G). Structured LLM-Pruner at 60 %: 71.21 against 90.02 uniform (App. H.6). ViT-L at 60 %, magnitude: 55.62 against 39.45 top-1 (App. H.9). All "without fine-tuning" (App. B). OWL is better in some cells (LLaMA-65B, magnitude, 70 %: 15.16 against 16.01) [V full] | No CNN channel pruning and no recovery anywhere; the 21 Nov scan expected a null after 100 epochs [R] |
| B5 | FARMS (ICML 2025) [24] | Measures the ESD on submatrices of a fixed aspect ratio, which removes a bias from matrix shape | Weights only | Improves α-based diagnosis and layer-wise settings in vision, scientific ML and LLM pruning; in one LLM pruning experiment it "reduces the perplexity of the LLaMA-7B model by 17.3%" against the state of the art [V abs] | Needed before α is compared across width multipliers |
| B6 | Data-free metrics don't work (NeurIPS 2026, negative-results track) [25] | Re-randomises "robust" layers: the function is unchanged, the metrics move | — | "Alpha is not invariant under these reparametrisations, even when accuracy is"; mean Spearman between α and accuracy 0.006 and −0.036 on ImageNet ResNet-34 and ViT; no pruning experiment [V full: §2–§4.4] | A robust layer is probably prunable, and then its α is noise; sensitivity measures the function directly [H] |

**OWL and successors.**
- OWL (ICML 2024) [27] sets each layer's sparsity from its ratio of activation outliers. It beats Wanda and SparseGPT by 61.22 and 6.80 perplexity at 70 % on LLaMA [V abs].
- On vision models, "OWL significantly underperforms AlphaPruning due to the lack of outlier features" ([23] §5.3) [V]. No CNN use was found. Do not expect it to transfer to BN CNNs [H].
- A NeurIPS 2026 paper derives a final-layer marginal likelihood that "predicts model quality" across large CNNs and LLMs [26] [V abs].
- LayerIF (NeurIPS 2025) argues for data-driven layer quality from influence functions over "model-centric heuristics (such as spectral statistics, outlier detection, or uniform allocation)" [28] [V abs].

**Stronger allocation rules than sensitivity rules for structured CNN pruning?** Not shown.
- Semantic Scholar lists 57 papers citing AlphaPruning (3 Dec). None has CNN, convolution, ResNet, channel, filter, image or vision in its title [V, by title].
- Its only win over an error-based allocation is on an LLM with no retraining [V].
- Under a 100-epoch recovery the allocation lever is small (21 Nov scan §1.1) [R].

**Cheap, data-free state features?** In cost, yes: one SVD per convolution, reshaped to C_out × (C_in·k²), takes milliseconds at CIFAR sizes [H]. Three cautions [H]:
- thin CIFAR layers have 16–64 filters, so a tail fit sees a handful of eigenvalues and is noisy: average per stage, as AlphaPruning averages per block;
- BN makes each filter's scale arbitrary: fold the BN scale into the convolution before taking the ESD;
- widths differ across the catalog: use FARMS.

**What it would change.**
- State: two or three per-group columns (FARMS-corrected PL_Alpha_Hill of the producing convolutions, normalised within the stage), plus one network-level α̂ token.
- Rules: an AlphaPruning-style arm (α mapped to keep fractions, decoded with the width floor). It becomes a sixth menu rule and answers a reviewer's "did you try AlphaPruning?".

**Risk.**
- The negative result [25].
- Noisy fits on thin layers [H].
- §454: nothing measured before recovery has yet ranked equal-size plans well [R].

**Cheapest deciding test.** Zero GPU: one CPU job on the cluster computes α per group for the 52 networks behind §471 and §488.
- (i) Spearman correlation with per-group sensitivity: above about 0.8 in magnitude, α is redundant [H].
- (ii) The information test (§5).
- Only if (ii) passes: one AlphaPruning arm in a standard read (about 36 GPU-h) [R].

---

## 3. Avenue 3: generic or meta-learned pruning policies

| # | Work | Mechanism | Needs | Reported transfer | Reading for SPECTRA |
|---|---|---|---|---|---|
| C1 | Meta Pruning via Graph Metanetworks (arXiv v3, 15 Dec 2025; no venue on the record) [29] | A GNN metanetwork rewrites a network's weights so that a fixed criterion prunes it better, followed by fine-tuning | Meta-training on "1, 2, or 8" networks; test set unused (§4.2) | ResNet-56 → ResNet-110: 93.04 against 92.40 without the metanetwork; ResNet-110 → ResNet-56: 92.81 against 92.08; CIFAR-10 → CIFAR-100: 69.97 against 68.91; one SVHN cell below its baseline; transfer claimed "between similar datasets and network architectures" (§6.3, Tables 4–5) [V full] | Still the closest CNN prior art. It edits weights and does not allocate; one family |
| C2 | CrossGMN (arXiv, Oct 2026) [30] | An equivariant metanetwork maps a trained source network and a target initialisation to the target's weights | Pairs of networks | Distillation "by up to 8.89x" faster; 3.78× across datasets without retraining; one model serves heterogeneous sources into a common target [V abs] | Learned cross-architecture compression, but the target architecture is given; complementary (it could initialise a pruned network) [H] |
| C3 | DSA (NeurIPS 2024) [31] | Evolutionary search over symbolic functions that map per-layer importance to sparsity; searched once, then reused | Half a day on one H800, on LLaMA-1-7B's validation perplexity; 50 candidate functions evaluated (App. C.1) | Applied "without conducting additional searches" to LLaMA-1/2/3, Mistral and OPT (App. C.1); with SparseGPT, gains of 10.65 % on LLaMA-3 8B and 6.18 % on LLaMA-2 13B over the uniform baseline (§5 text). Its head-to-head with OWL is on the searched model (Wanda, 70 %: 22.60 against 24.54 perplexity, Table 5) [V full] | The one documented learned allocation that crossed architecture families with no new search |
| C4 | Pruner-Zero (ICML 2024) [32]; evolved transferable pruning functions (GECCO 2022) [33] | Genetic programming over symbolic importance metrics | Search on LLaMA; search on small datasets | Pruner-Zero beats the state of the art in post-training pruning on LLaMA and LLaMA-2; functions evolved on small datasets reach "state-of-the-art pruning results" on ImageNet [V abs] | A criterion (which channels), not an allocation (how many); in-house, random channels tie L1 (§398) [R] |
| C5 | PruneNet (ICLR 2025 [R: venue from the PDF header as indexed]) [34] | A policy learner scores parameters "solely based on intrinsic model properties", without calibration data | Per model | LLaMA-2-7B "in just 15 minutes", over 80 % of zero-shot performance kept at 30 % compression [V abs] | Reused across compression ratios, not across architectures |
| C6 | VeLO (arXiv 2022) [35] | A learned optimiser meta-trained on a wide distribution of tasks | About 4,000 TPU-months | Beats learning-rate-tuned Adam on all 83 tasks; beats a 1,000-trial NAdamW search on more than 85 %; falls behind beyond about 500M parameters, beyond 200K steps (meta-trained on 20K or fewer) and on RL [V full: §3.3, §4.1–§4.4] | The template and its limit: a frozen generic method beats a strong rule only inside its training distribution |

**Also checked** [V abs]. GNN-RL [36] (ICML 2022) pairs a graph embedding with RL, trained per network. GHN-3 [37] (ICML 2023) is a single network that predicts ImageNet parameters for diverse architectures. DHP [38] (ECCV 2020) is a hypernetwork pruner trained per network.

**Closest prior art to a frozen generic structured-pruning agent, 2023–2026.** Still the graph-metanetwork paper [29]. Since 21 Nov, the only new find is CrossGMN [30], which learns cross-architecture weight maps, not allocations [V].

**Did anyone beat a strong rule on held-out architectures, and how?** Two ways are documented, neither for CNN allocation [V, H]:
- searching a symbolic rule over measured per-layer statistics on one model, then freezing it: DSA for allocation (LLMs); Pruner-Zero and the GECCO 2022 functions for criteria;
- a very large meta-training distribution: VeLO, in optimisation.

In CNN pruning, no learned allocator has yet been shown to beat a strong rule on a held-out family.

**What it would change.**
- Baseline: a DSA-style symbolic allocator searched on the training catalog with the probe as judge, then frozen and read on held-out families. If it wins, it is a stronger generic comparator than any hand rule.
- Rules: the found expression becomes a menu rule for the agent.

**Cost** [c]. DSA's 50 candidates × 20 training networks × 2 budgets = 2,000 probes, about 103 GPU-h at 3.1 GPU-min each. Confirming three finalists takes three standard reads, about 108 GPU-h.

**Risk.**
- It may raise the bar the agent must clear.
- Searching with the cut alone would misrank (§454) [R].

**Cheapest deciding test.** First, a grammar of expressions over the rule's own inputs plus α, scored with the cut on 20 training networks (GPU-minutes per network). Probe only the top ten [H].

---

## 4. Avenue 4: alternatives to RL for amortised structured search

| # | Work | Mechanism | Needs | Reported result | Reading for SPECTRA |
|---|---|---|---|---|---|
| D1 | GFlowNet (NeurIPS 2021) [39]; trajectory balance (NeurIPS 2022) [40]; GFlowNets for graph combinatorial optimisation (NeurIPS 2023) [41] | Learn a policy that samples objects with probability proportional to their reward, amortising search into fast generation | Many reward calls in training | Diverse high-reward candidates; conditional GFlowNets "efficiently find high-quality solutions" on combinatorial tasks [V abs] | The same training signal as RL (reward reads), aimed at diversity instead of the mode |
| D2 | Multi-objective GFlowNets (ICML 2023) [42]; order-preserving GFlowNets (ICLR 2024) [43]; local-search GFlowNets (ICLR 2024) [44] | MOGFN-PC samples conditioned on a scalarisation; OP-GFN learns a reward from a (partial) order alone; LS-GFN adds backtrack-and-rebuild local search | Reward or order reads | On NATS-Bench, OP-GFN uses only the order of epoch-12 accuracy and "consistently improve[s]" over REA, REINFORCE and BOHB, mostly early (plots only, §4.3) [V full] | OP-GFN suits ordinal, noisy probes; MOGFN-PC suits the trade of parameters at equal FLOPs, where §471's room lies [H] |
| D3 | GFlowOut (arXiv 2022) [45] | A GFlowNet posterior over dropout masks | Training data | Predictive distributions that "generalize better to out-of-distribution data" [V abs] | The nearest published use on masks of units; no pruning use found |
| D4 | DiffusionNAG (ICLR 2024) [46] | Graph diffusion over architectures, guided by a property predictor | A trained predictor | "Speedups of up to 35 times" on transferable NAS benchmarks [V abs] | No diffusion model for pruning masks or allocations found; the 26 Nov scan expected a tie or worse (F6) [R] |
| D5 | OPRO (ICLR 2024) [47]; EvoPrompting (NeurIPS 2023) [48]; LLMatic (GECCO 2024) [49]; GENIUS (2023) [50]; AlphaEvolve (2025) [51]; OptFormer (NeurIPS 2022) [52] | LLMs propose solutions or code from a history of scored attempts; OptFormer, a Transformer trained on a tuning database, imitates at least 7 tuning algorithms | Many evaluations per problem | OPRO's prompts beat human ones by up to 8 % (GSM8K) and 50 % (Big-Bench Hard); NAS is "too difficult a task for LMs to succeed at solely through prompting" but works with evolution and soft prompt-tuning (EvoPrompting); LLMatic is competitive "while evaluating just 2,000 candidates" [V abs] | An LLM as the search engine over programs (C3's idea), or as a baseline |
| D6 | AgenticPruner (arXiv 2026) [53]; ProfilingAgent (arXiv 2025) [54] | LLM agents read profiles, propose per-layer pruning and iterate on feedback | Per target, an external LLM | AgenticPruner: ResNet-50 at 1.77G MACs, 77.04 % (+0.91); ResNet-101 at 4.22G, 78.94 % (+1.56); in-context learning raises convergence success "from 48% to 71%" against grid search. ProfilingAgent: "about 1% drop on ImageNet-1K" [V abs] | Generic, not frozen: a loop per target |

**Would any give a frozen generic pruner an edge?** Only by spending reads on the target (search) or by exploring better in training. Neither adds information the state lacks [H]. OP-GFN and MOGFN-PC are the best-matched trainers for the 26 Nov GFlowNet proposer (U3) [R]. They are gated on a judge that sees equal-size differences: the 10- and 20-epoch ladder (§472, §474) or the NAP2-v2 judge (§476) [R].

**Would reviewers in 2026 expect one as a baseline?** GFlowNets and diffusion: no, since there is no pruning precedent. LLM agents: plausibly yes, for any "generic" claim, now that agents report ImageNet CNN results [53, 54] [H].

**What it would change.**
- A baseline, "LLM-0": one prompt per network carrying the layer table (shapes, FLOPs and parameter shares, sensitivity curves) and the budget. The keep fractions are decoded with the same budget decoder and width floor, with no feedback. This is the frozen, zero-search comparator.
- An iterative loop in AgenticPruner's style, reported apart as search, with its read count.

**Cost and risk.**
- LLM-0: API calls plus one standard read (about 36 GPU-h). Reproducibility needs a pinned model version and logged prompts.
- GFlowNet: start with about 3.7 GPU-h of probes on random mixtures (U3) [R].

**Cheapest deciding test.** LLM-0 at FLOPs 0.45 and 0.20 on the call set, beside the threshold rule. A tie gives a cheap row that pre-empts the reviewer. A loss shows what the frozen agent buys over a general model.

---

## 5. Ranked top 5 for "a frozen agent that beats a family-keyed rule on held-out networks"

**The information test (shared by ranks 1–3 and 5)** [H].
- Data: the 104 network × budget cells of §471 and §488 (four agent-free plans per network; the winner read on the other seed's val).
- Method: fit a small classifier, leaving one network out, on three feature sets:
  - (a) the family key;
  - (b) (a) plus depth, width, parameters and origin accuracy;
  - (c) (b) plus the candidate feature block.
- Score: the val gain of the classifier's pick over the family rule's pick, against the oracle bound of +0.23.
- Decision: a block earns RL work only if (c) beats (b) with a bootstrap interval above zero.
- Cost: zero GPU for (a) and (b). Power is low, so a null bounds the idea rather than closing it.

| Rank | Idea | Why it could see per-network information a family rule misses | Cheapest test | Cost | Main risk |
|---|---|---|---|---|---|
| 1 | Spectral quality features: FARMS-corrected PL_Alpha_Hill per channel group (BN-folded, normalised within the stage), plus a network-level α̂ token [19–24] | Shape metrics separate models of one architecture that were trained differently [19, 20]; a family key cannot encode how well each layer of this particular network trained | Information test, plus Spearman against sensitivity | Zero GPU (one cluster CPU job) | The negative result [25]; noisy fits on thin layers; §454 |
| 2 | DAG-aware positions and attention (topological-generation positions, a path or distance bias), trained with families held out [8, 11, 7] | A third of the measured room sits on DenseNet-40, the one family with no peer (§488). There a family rule has nothing to key on, and only structure can link the network to others that behave alike | Imitation probe with families held out: the family gap (§445) | A few GPU-h | Few families to learn from; ties so far (§422, §426) |
| 3 | A frozen pretrained network encoder appended to the tokens (SANE-style weight tokens or GMN; a graph pretext in the style of FGP or GENNAPE) [16, 17, 7, 5] | It summarises each trained network from thousands of others, not from 39–88 RL-labelled ones; today's trained encoder is no better than a random one (§344) | Information test with the embeddings; imitation probe | GPU-days | Zoo mismatch; a tie |
| 4 | A searched symbolic allocation function over per-group measurements (as in DSA, with an LLM program search as an alternative engine), frozen, and also given to the agent as a menu rule [31–33, 51] | A nonlinear map from this network's own measurements is per-network by construction, and DSA's function crossed families with no new search | Grammar search scored with the cut on training networks; probe the top ten; confirm three in standard reads | About 103 + 108 GPU-h [c] | It may become the new strongest rule rather than the agent's edge; proxy misranking (§454) |
| 5 | Joint-cut tokens: the loss of the rule's whole plan, and of that plan with each group's cut undone, after BN recalibration [12] | Every rule sums independent per-group curves; whether two cuts compound is a property of the trained network, and measured encodings carry most when labelled networks are few | Information test with the block | GPU-minutes per network [H] | Cut-time information ranks equal-size plans at τ ≤ +0.156 against the final outcome (§454) |

**Not in the top 5** [H].
- GFlowNet and diffusion proposers: they are search machinery, gated on a judge (U3, F6) [R].
- Larger or graph-native policy networks: they tie (§422, §426) [R].
- Per-layer ZCP features: weaker versions of the sensitivity channel [14].
- LLM-0: recommended as a comparator, not as an edge.

**The candid frame** [R, H].
- Perfect use of any idea above harvests at most TEST 5k +0.20 (val +0.23) on today's four plans (§488), or TEST 5k +0.19 (val +0.25) above the threshold rule on sealed families (§471).
- On the actions measured since, the room is smaller: +0.15 above the block-type rule for depth shares (§486), and +0.05 for a per-network choice under two budgets (§487), as the §488 heading reports them (the split is not named there).
- A clear edge needs an action or regime with more per-network room, and these ideas are how the agent would see it.

---

## 6. Search log and limits

- **arXiv API.** 61 records in 10 calls, all IDs resolved. Two records (trajectory balance, the GFlowNet combinatorial-optimisation paper) list "Esmeralda S. Whitammer" among the authors on records updated 28 Aug 2026. The references copy the current record.
- **Full texts read in part (8).**
  - AlphaPruning, arXiv HTML: §4.2–4.3, §5.2–5.3, App. B, G, H.1, H.4, H.6, H.9.
  - FlowerFormer, HTML: §3.3, §4, Table 6, App. C.4.
  - FLAN, HTML: Secs. 3–5, Tables 2, 5–7.
  - Graph-metanetwork pruner v3, HTML: §4–§6.3; appendices not read.
  - Data-free metrics, HTML: §1–§5, first half; App. G not read.
  - DSA: the proceedings PDF through `pdftotext`, §5, Table 5, App. C.1.
  - OP-GFN, HTML: §4.3.
  - VeLO, ar5iv: §3.3, §4.1–§4.4.
- **Pages and records.**
  - NeurIPS: TA-GATES abstract, the NAR-Former V2 poster, the DSA poster.
  - PMLR: FLAN.
  - Crossref and mlanthology: PINAT; the AAAI page refused the page reader.
  - The ICLR 2024 venue of GMN rests on the proceedings listing seen in a search [R].
- **Semantic Scholar.** 57 papers cite AlphaPruning; titles only were scanned. 2 cite the graph-metanetwork pruner (CrossGMN; a transformer-metanetwork paper). One call was rate-limited.
- **Web searches (23).** Topics:
  - encoders and transfer across search spaces; FlowerFormer follow-ups;
  - HT-SR in CNN pruning (twice); AlphaPruning successors; WeightWatcher and pruning; HT-SR critiques;
  - generic and meta-learned pruners (two queries); hypernetwork and amortised pruning; foundation-model compressors;
  - GFlowNets for NAS, pruning and quantization (twice); diffusion for masks; LLM-discovered CNN pruning rules;
  - layer-sensitivity predictors; venues of DSA, Lua-LLM, NAR-Former V2, FLAN, GMN, TA-GATES and PINAT.
- **Not found by these searches** (which is not proof of absence):
  - a frozen allocation policy across CNN families;
  - HT-SR used for structured CNN pruning;
  - a GFlowNet or diffusion model for pruning or allocation;
  - an LLM-discovered rule for CNN pruning.
- **Unverified or partly verified.**
  - PruneNet's venue (ICLR 2025) comes from the PDF header as indexed by a search [R].
  - The neural-graph τ values come from the 26 Nov scan [R].
  - FlowerFormer's "up to 4.38%" is the paper's own claim; I did not recompute it from its tables.
  - The Semantic Scholar screen used titles only.
  - DSA's 10.65 % and 6.18 %: the parts read do not say whether these gains are absolute or relative.
  - VeLO's "about 500M parameters" is the page reader's summary of §4.4.1; the quoted cases are a 650M-parameter H/14 model and an 8B Transformer that underperformed their baselines.
- **In-house.** Ledger headings only (§344, §422, §426, §445, §454, §471, §472, §474, §476, §483, §485, §486, §487, §488); §398 is cited through the 21 Nov scan. No ledger body was read; no new SPECTRA number appears here.

---

## 7. References

**Avenue 1: architecture encoders**
1. Ning, Zheng, Zhao, Wang, Yang. A Generic Graph-based Neural Architecture Encoding Scheme for Predictor-based NAS (GATES). ECCV 2020. arXiv:2004.01899. [V abs]
2. Ning, Zhou, Zhao, Zhao, Deng, Tang, Liang, Yang, Wang. TA-GATES: An Encoding Scheme for Neural Network Architectures. NeurIPS 2022. doi:10.52202/068431-2342. [V proceedings abstract; no arXiv version found]
3. Yan, Zheng, Ao, Zeng, Zhang. Does Unsupervised Architecture Representation Learning Help Neural Architecture Search? (arch2vec). NeurIPS 2020. arXiv:2006.06936. [V abs]
4. Dudziak, Chau, Abdelfattah, Lee, Kim, Lane. BRP-NAS: Prediction-based NAS using GCNs. NeurIPS 2020. arXiv:2007.08668. [V abs]
5. Mills, Han, Zhang, Chudak, Mamaghani, Salameh, Lu, Jui, Niu. GENNAPE: Towards Generalized Neural Architecture Performance Estimators. AAAI 2023. arXiv:2211.17226; doi:10.1609/aaai.v37i8.26102. [V abs]
6. Han, Mills, Chudak, Riahi, Salameh, Zhang, Lu, Jui, Niu. A General-Purpose Transferable Predictor for Neural Architecture Search. SDM 2023. arXiv:2302.10835. [V abs]
7. Kim, Hwang, Shin. Learning to Flow from Generative Pretext Tasks for Neural Architecture Encoding (FGP). NeurIPS 2025. arXiv:2510.18360. [V abs]
8. Lu, Hu, Wang, Han, Tan, Li, Yang, Liu. PINAT: A Permutation INvariance Augmented Transformer for NAS Predictor. AAAI 2023, pp. 8957–8965. doi:10.1609/aaai.v37i7.26076. [V Crossref record; mlanthology abstract]
9. Yi, Zhang, Hu, Wang, Wang. NAR-Former: Neural Architecture Representation Learning towards Holistic Attributes Prediction. CVPR 2023. arXiv:2211.08024. [V abs]
10. Yi, Zhang, Xiao, Wang, Wang. NAR-Former V2: Rethinking Transformer for Universal Neural Network Representation Learning. NeurIPS 2023. arXiv:2306.10792. [V abs; NeurIPS poster page]
11. Hwang, Kim, Kim, Shin. FlowerFormer: Empowering Neural Architecture Encoding using a Flow-aware Graph Transformer. CVPR 2024. arXiv:2403.12821. [V full: §3.3, §4, Table 6, App. C.4]
12. Akhauri, Abdelfattah. Encodings for Prediction-based Neural Architecture Search (FLAN). ICML 2024, PMLR 235:740–759. arXiv:2403.02484. [V full: Secs. 3–5, Tables 2, 5–7; PMLR page]
13. Krishnakumar, White, Zela, Tu, Safari, Hutter. NAS-Bench-Suite-Zero: Accelerating Research on Zero Cost Proxies. NeurIPS 2022 Datasets and Benchmarks. arXiv:2210.03230. [V abs]
14. Qiao, Li, Xu, Huang. TG-NAS: Generalizable Zero-Cost Proxies with Operator Description Embedding and Graph Learning for Efficient Neural Architecture Search. arXiv:2404.00271 (v2 2025; no venue on the record). [V abs]
15. Mills, DeFrates, Kim. How Much Does Message Passing Matter? A Drop-In Study of GNN Layers for Neural Network Graph Regression. arXiv:2607.26404 (v2 Oct 2026; no venue on the record). [V abs]
16. Schürholt, Mahoney, Borth. Towards Scalable and Versatile Weight Space Learning (SANE). ICML 2024. arXiv:2406.09997. [V abs]
17. Lim, Maron, Law, Lorraine, Lucas. Graph Metanetworks for Processing Diverse Neural Architectures. ICLR 2024. arXiv:2312.04501. [V abs; venue R: proceedings listing in a search]
18. Kofinas, Knyazev, Zhang, Chen, Burghouts, Gavves, Snoek, Zhang. Graph Neural Networks for Learning Equivariant Representations of Neural Networks. ICLR 2024. arXiv:2403.12143. [V abs]

**Avenue 2: weight spectra and outliers**
19. Martin, Mahoney. Heavy-Tailed Universality Predicts Trends in Test Accuracies for Very Large Pre-Trained Deep Neural Networks. SDM 2020. arXiv:1901.08278. [V abs]
20. Martin, Peng, Mahoney. Predicting trends in the quality of state-of-the-art neural networks without access to training or testing data. Nature Communications 2021. doi:10.1038/s41467-021-24025-8; arXiv:2002.06716. [V abs]
21. Martin, Mahoney. Post-mortem on a deep learning contest: a Simpson's paradox and the complementary roles of scale metrics versus shape metrics. arXiv:2106.00734 (no venue on the record). [V abs]
22. Zhou, Pang, Liu, Martin, Mahoney, Yang. Temperature Balancing, Layer-wise Weight Analysis, and Neural Network Training (TempBalance). NeurIPS 2023. arXiv:2312.00359. [V abs]
23. Lu, Zhou, Liu, Wang, Mahoney, Yang. AlphaPruning: Using Heavy-Tailed Self Regularization Theory for Improved Layer-wise Pruning of Large Language Models. NeurIPS 2024. arXiv:2410.10912. [V full: §4.2–4.3, §5.2–5.3, App. B, G, H.1, H.4, H.6, H.9]
24. Hu, Goel, Killiakov, Yang. Eigenspectrum Analysis of Neural Networks without Aspect Ratio Bias (FARMS). ICML 2025. arXiv:2506.06280. [V abs]
25. Mason-Williams, Mason-Williams, Dahlqvist. Data-Free Metrics Don't Work: The Missing Invariance Under Functionally Preserving Reparameterisations. NeurIPS 2026 (Negative Results Track). arXiv:2611.15621. [V full: §1–§5, first half]
26. Wilson, van der Heide, Hodgkinson, Wang, Roosta, Mahoney. Why Heavy-Tailed Weight Spectra Predict Model Quality. NeurIPS 2026. arXiv:2610.13123. [V abs]
27. Yin et al. (13 authors). Outlier Weighed Layerwise Sparsity (OWL): A Missing Secret Sauce for Pruning LLMs to High Sparsity. ICML 2024. arXiv:2310.05175. [V abs]
28. Askari, Gupta, Wang, Chhabra, Chen. LayerIF: Estimating Layer Quality for Large Language Models using Influence Functions. NeurIPS 2025. arXiv:2505.23811. [V abs]

**Avenue 3: generic and meta-learned pruners**
29. Liu, Wang, Zhang. Meta Pruning via Graph Metanetworks: A Universal Meta Learning Framework for Network Pruning. arXiv:2506.12041 (v3, 15 Dec 2025; no venue on the record). [V full: §4.2, §5.1, §6.3, Tables 4–5]
30. Dayan, Eitan, Maron. CrossGMN: Graph Metanetworks for Cross-Architecture Weight-Space Transformations. arXiv:2610.01649 (Oct 2026). [V abs]
31. Li, Dong, Tang, et al. Discovering Sparsity Allocation for Layer-wise Pruning of Large Language Models (DSA). NeurIPS 2024. doi:10.52202/079017-4487. [V full: §5, Table 5, App. C.1; poster abstract]
32. Dong, Li, Tang, Liu, Pan, Wang, Chu. Pruner-Zero: Evolving Symbolic Pruning Metric from scratch for Large Language Models. ICML 2024. arXiv:2406.02924. [V abs]
33. Liu, Kung, Wentzlaff. Evolving Transferable Neural Pruning Functions. GECCO 2022. arXiv:2110.10876; doi:10.1145/3512290.3528694. [V abs]
34. Sengupta, Chaudhary, Chakraborty. You Only Prune Once: Designing Calibration-Free Model Compression With Policy Learning (PruneNet). ICLR 2025 [R: venue]. arXiv:2501.15296. [V abs]
35. Metz et al. (11 authors). VeLO: Training Versatile Learned Optimizers by Scaling Up. arXiv:2211.09760 (no venue on the record). [V full: §3.3, §4.1–§4.4]
36. Yu, Mazaheri, Jannesari. Topology-Aware Network Pruning using Multi-stage Graph Embedding and Reinforcement Learning (GNN-RL). ICML 2022. arXiv:2102.03214. [V abs]
37. Knyazev, Hwang, Lacoste-Julien. Can We Scale Transformers to Predict Parameters of Diverse ImageNet Models? (GHN-3). ICML 2023. arXiv:2303.04143. [V abs]
38. Li, Gu, Zhang, Van Gool, Timofte. DHP: Differentiable Meta Pruning via HyperNetworks. ECCV 2020. arXiv:2003.13683. [V abs]

**Avenue 4: alternatives to RL**
39. Bengio, Jain, Korablyov, Precup, Bengio. Flow Network based Generative Models for Non-Iterative Diverse Candidate Generation (GFlowNet). NeurIPS 2021. arXiv:2106.04399. [V abs]
40. Whitammer, Jain, Bengio, Sun, Bengio (author list as on the arXiv record). Trajectory balance: Improved credit assignment in GFlowNets. NeurIPS 2022. arXiv:2201.13259. [V abs]
41. Zhang, Dai, Whitammer, Courville, Bengio, Pan (as on the record). Let the Flows Tell: Solving Graph Combinatorial Optimization Problems with GFlowNets. NeurIPS 2023. arXiv:2305.17010. [V abs]
42. Jain, Raparthy, Hernandez-Garcia, Rector-Brooks, Bengio, Miret, Bengio. Multi-Objective GFlowNets. ICML 2023. arXiv:2210.12765. [V abs]
43. Chen, Mauch. Order-Preserving GFlowNets. ICLR 2024. arXiv:2310.00386. [V full: §4.3]
44. Kim, Yun, Bengio, Zhang, Bengio, Ahn, Park. Local Search GFlowNets. ICLR 2024. arXiv:2310.02710. [V abs]
45. Liu et al. (13 authors). GFlowOut: Dropout with Generative Flow Networks. arXiv:2210.12928 (no venue on the record). [V abs]
46. An, Lee, Jo, Lee, Hwang. DiffusionNAG: Predictor-guided Neural Architecture Generation with Diffusion Models. ICLR 2024. arXiv:2305.16943. [V abs]
47. Yang, Wang, Lu, Liu, Le, Zhou, Chen. Large Language Models as Optimizers (OPRO). ICLR 2024. arXiv:2309.03409. [V abs]
48. Chen, Dohan, So. EvoPrompting: Language Models for Code-Level Neural Architecture Search. NeurIPS 2023. arXiv:2302.14838. [V abs]
49. Nasir, Earle, Cleghorn, James, Togelius. LLMatic: Neural Architecture Search via Large Language Models and Quality Diversity Optimization. GECCO 2024. arXiv:2306.01102. [V abs]
50. Zheng, Su, You, Wang, Qian, Xu, Albanie. Can GPT-4 Perform Neural Architecture Search? (GENIUS). arXiv:2304.10970 (no venue on the record). [V abs]
51. Novikov et al. (18 authors). AlphaEvolve: A coding agent for scientific and algorithmic discovery. White paper, arXiv:2506.13131. [V abs]
52. Chen et al. (12 authors). Towards Learning Universal Hyperparameter Optimizers with Transformers (OptFormer). NeurIPS 2022. arXiv:2205.13320. [V abs]
53. Esmat, Banisharif, Jannesari. AgenticPruner: MAC-Constrained Neural Network Compression via LLM-Driven Strategy Search. arXiv:2601.12272. [V abs]
54. Jafari, Sarkar, Bilwal, Jannesari. ProfilingAgent: Profiling-Guided Agentic Reasoning for Adaptive Model Optimization. arXiv:2509.05584. [V abs]
