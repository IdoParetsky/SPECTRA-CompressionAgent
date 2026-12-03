# Structured pruning, refreshed for 2024–2026: allocation rules, block removal, recovery and evaluation (3 Dec 2026)

Compiled 3 Dec 2026 (IST) by the literature subagent at Ido's GO; read-only except this file. It updates and extends the earlier scans in `docs/paper/lit/` and does not repeat them: each section names what is already covered and where. Sources opened this session are in §8.

**Labels.** [V] read at the source this session (arXiv abstract or HTML, ar5iv, a venue page, a GitHub file). [R] second-hand: an earlier scan in this folder, another paper's reprint, or a search-result listing. [H] my inference or arithmetic. [U] not established. In-house facts are cited by ledger section (§N) or queue row; they are context, not literature.

**Terms.**
- FLOPs kept = the fraction of the unpruned network's FLOPs left (9× = 0.11). C10 / C100 = CIFAR-10 / CIFAR-100.
- KD = knowledge distillation (the pruned network also learns the unpruned network's soft outputs). BN = batch normalisation. LR = learning rate. SL = DepGraph's sparse-learning phase before the cut.
- A cell = one network × budget × seed × arm with its own 100-epoch recovery. WBLK's registration prices one at about 10 GPU-min on an RTX 4090 (72 cells ≈ 12 GPU-h) [R queue row WBLK].
- G2 = our recovery (draft §4.2, lines 446–451 [V]): SGD with momentum 0.9, weight decay 5·10⁻⁴, LR 0.1 cosine to 0 over 100 epochs, batch 256, crop and flip, gradients clipped at 1.0, last epoch kept.

**A discrepancy to settle.** The brief gives the recovery as "lr 0.01 cosine". The draft's G2 uses LR 0.1 at batch 256. LR 0.01 is the code default in `src/fortify.py` (draft §4.2) and was §330's recipe for narrow networks before G2 [V draft]. This scan assumes G2; which one the brief meant is [U].

## 0. Read first (decision-relevant)

1. **No 2024–2026 allocation rule is shown to beat a tuned sensitivity rule under one long recovery** [V: none found].
   - The gains at DepGraph's cells since 2023 come from the procedure: a regulariser or SL before the cut, or pruning inside a from-scratch run.
   - ETP: VGG-19 C100 at 9.03×, −2.20, against DepGraph-with-SL's −3.11 at 8.92× [V]. ATO: ResNet-50 ImageNet +0.46 at 0.448 FLOPs kept, after 240 epochs from scratch [V].
   - A Hessian criterion (OBA, ICLR 2025) adds +0.36 over Taylor on ResNet-50 at 2× under one recipe [V]. Its CIFAR recovery runs at LR 0.001, where criteria differ most [H].
2. **The cheapest stronger same-loop rule is isomorphic global ranking.**
   - Torch-Pruning enables it with `isomorphic=True` beside `global_pruning=True`, "to improve global ranking" [V].
   - It targets the over-pruning that sank our global-magnitude ranking at FLOPs 0.20 (−4.43 [−8.41, −0.48] below the prior, against +0.37 at 0.45) and our LAMP adaptation (−6.63 and −7.57) (§442) [R].
   - At 0.45 the global ranking was already the val-best plan on some of T1's networks, which is why ENV pursued a wider menu (§442) [R]. A version that does not collapse at 0.20 is the natural next entry [H].
   - [H] I expect it to stay below the sensitivity rule on thin ResNets. A 2026 reviewer will still ask for it.
3. **For block choice, the best-supported rule is an iterative lesion.**
   - SLEB (ICML 2024) re-scores every remaining block on the current model after each removal, and "avoids the removal of a continuous sequence of blocks" [V].
   - After recovery, a positional rule nearly ties a measured one: "the curves nearly lie on top of each other" (Gromov et al., ICLR 2025) [V].
   - In language models at 25 % of layers removed, dropping the last layers is the best of seven rules (perplexity, block influence, Taylor, two magnitudes, random) on 3 of 4 models, Taylor on the fourth; at 50 %, perplexity beats it on 3 of 4 (ICLR 2026) [V].
   - WBLK already screens lesion, deepest-first, shallowest-first and spread orders (queue row WBLK) [R]. The iterative lesion is the one missing order.
4. **MobileNetV2's loss under block removal matches the literature.**
   - On ImageNet, removing whole layers of MobileNetV2 costs 3.23 points (72.89 → 69.66). Removing activations and merging layers holds accuracy at a larger speed-up (LayerMerge, ICML 2024) [V].
   - Merging builds larger dense kernels, so it pays under a latency budget, not a FLOPs one [H].
5. **On CIFAR our recovery is not behind; on ImageNet it is.**
   - DepGraph's reproduce script defaults to 100 fine-tune epochs at LR 0.01, ÷10 at 60 and 80, batch 128 [V]. G2 matches it in length and adds the large-LR lever of Le & Hua (in-house §221–§253) [R].
   - We are shorter than pipelines with an SL phase (100 more epochs by the same defaults [V]) or with from-scratch pruning (ATO: 300 epochs on CIFAR [V]).
   - On ImageNet, our 90-epoch step-LR flow is the field's floor. The 2024–2026 rows above 76.5 use 160–240 epochs, CutMix or Mixup, or KD with weight averaging [V ATO; R ModHiFi, AgenticPruner].
6. **§444's KD drop fits the capacity-gap literature; it does not show that KD fails.**
   - KD lowered every thin ResNet and raised both MobileNetV2s (§444) [R]. "Small students are unable to mimic large teachers" (Cho & Hariharan, ICCV 2019) [V].
   - KD gains need consistent views and long schedules. With one crop shared by teacher and student, a ResNet-50 student reaches 74.95 against a fixed teacher's 73.75 at 30 epochs, and 80.08 against 77.76 at 300 (Beyer et al., CVPR 2022) [V].
   - Untuned T = 4, α = 0.7 is one point in a space with known remedies: a weaker or pruned teacher, or a relation loss.
7. **A 2026 reviewer will find our statistics thin at two points; the design holds.**
   - The 9 held-out networks come in families, so a bootstrap over networks overstates the sample.
   - One network can carry a pooled mean (DGATE: "one of them carrying most of the gain") [R].
   - rliable's interquartile mean, stratified bootstrap and probability of improvement (NeurIPS 2021) [V], with a hierarchical bootstrap over family → network → seed, answer both at zero GPU [H].

## 1. Criteria and layer-wise allocation since DepGraph (avenue 1)

Already carded, not repeated: DepGraph, OCSPruner, HALP, OSSCAR, Isomorphic Pruning, FAIR-Pruner, Relative Repairability, SPDY, LAMP, Group Fisher, CoSeP, ModHiFi, AgenticPruner (`LIT_CARDS_FOR_GILAD_22NOV.md`; `LIT_AGENT_VS_RULE_22NOV.md` §5–§6; `LIT_AGENT_UP_24NOV.md` §7).

| Work (venue) | Label | Headline, in a setting near ours | What it would change in SPECTRA | Cost; risk | Cheapest deciding test |
|---|---|---|---|---|---|
| OBA, Optimal Brain Apoptosis (ICLR 2025) | [V] T2, T3, App. A | ResNet-50 ImageNet at 2.00×, one recipe: OBA 75.62 (−0.53), C-OBS 75.48, EigenDamage 75.30, Taylor 75.26 (−0.89), magnitude 75.12 (−1.03) (T2). ResNet-32 C100 (base 78.17) at about 0.06 FLOPs kept: OBA 67.81, magnitude 66.09, EigenDamage 65.72, Taylor 64.56 (T3). CIFAR recovery: 150 epochs, LR 0.001, ÷10 at 80 and 120, batch 64 | A Hessian-vector-product group score inside a global ranking: one more same-loop rule or menu entry | A few backward passes per group; code released. Risk: its gaps come from a small-LR fine-tune, which inflates criterion differences (Le & Hua) [R]. Its text's −0.79 at 6 % FLOPs disagrees with its own T3 [V] | OBA-scored global ranking against the threshold rule at FLOPs 0.20, 3 thin ResNets × 2 seeds under G2 (12 cells ≈ 2 GPU-h) |
| Isomorphic Pruning (ECCV 2024), as Torch-Pruning ships it | [R] numbers; [V] flag | ResNet-50 ImageNet 76.13 → 75.91 at 0.499 FLOPs kept; MobileNetV2 71.88 → 68.91 at 0.469 (LIT_CARDS) [R]. Torch-Pruning: `isomorphic=True` "to improve global ranking" [V] | Global ranking done within sub-structures of the same type: the modern fix for global ranking's over-pruning | Our gmF rule is an in-loop re-implementation (queue row ENV) [R], so a small code change, not a flag [H]. Risk: our global ranking collapsed at FLOPs 0.20 (−4.43, §442) [R]; isomorphic ranking may only soften that | ENV's registered screen (best plan by seed-mean val on ≥ 3 of T1's 9 networks) with gmF-isomorphic added; then 36 cells ≈ 6 GPU-h for a call |
| ETP (arXiv 2025) and Torque (WACV 2024) | [V] ETP T1; Torque via ETP's reprint | VGG-19 C100 at 9.03×: 73.50 → 71.30 (−2.20), against DepGraph with SL −3.11 at 8.92× and Torque −7.16 at 8.88×. ResNet-56 C10 at 2.93×: +0.22. ResNet-50 at 2.30×: −0.53. Setup "follows" DepGraph and Torque; epochs not in the text read | None for allocation: a regulariser during training, like SL | — | None; caption it as a different procedure |
| ATO, Auto-Train-Once (CVPR 2024) | [V] T2, T3, §7 | ResNet-56 C10: 93.50 → 93.74 at 0.450 kept, 93.48 at 0.347. ResNet-50 ImageNet: 76.13 → 76.59 at 0.448, 76.07 at 0.383, 74.77 at 0.290. From scratch: 300 epochs on CIFAR, 240 on ImageNet; a controller network trained on 5 % of the data | Sets the 2024 ImageNet bar near 2× with a from-scratch procedure | — | None; caption. Our ImageNet arms are a one-shot cut plus 90 epochs: 75.24–75.42 at 0.48 (§430) [R] |
| HESSO (arXiv 2024, rev. 2025) and OTOv3 (arXiv 2023) | [V] | No CIFAR rows; ResNet-50 only in a figure. HESSO claims less tuning than OTOv2's optimiser: one recipe across three applications (T8) | None for our cells: generic as code, but trained anew per network | — | None |
| SNOWS (arXiv 2024), ZipLM (NeurIPS 2023); OSSCAR [R] | [V] abstracts | Second-order reconstruction of the kept weights at the cut, with no retraining. ZipLM removes the components "with the worst loss-versus-runtime trade-off" (language models) | A better network at the cut gives a sharper short-recovery judge and sensitivity measurement, not a better final accuracy [H] | Calibration passes per layer. Risk: worth points with no recovery, tenths after a long one (LIT_AGENT_VS_RULE §6) [R] | Does a least-squares refit after the cut raise the 125-step judge's rank agreement (Kendall τ) with the 100-epoch result on recorded plans? A few GPU-h |

**Also checked.**
- SPA is still arXiv v1 of 3 Mar 2024, with no venue [V].
- LeanFlex-GKP (CVPR 2025): grouped kernel pruning, one-shot, post-training, data-agnostic [R: CVF listing; the page refused automated reads].
- TPV/JBR (comment: ICML 2026) gives a label-free criterion "on par with leading baselines"; its abstract has no numbers [V].
- A bi-sparse matrix factorisation preprint (31 Oct 2026) gives no numbers in its abstract [V].

**Reading [H].**
- Every 2024–2026 gain above DepGraph at its home cells changes the training: SL, a regulariser, or pruning from scratch. `LIT_AGENT_UP_24NOV.md` §7 reached the same verdict, and nothing new contradicts it. In-house, the rule measured after DepGraph's SL is level with DepGraph (§450) [R].
- Criterion papers compare under weak recoveries (OBA's CIFAR LR is 0.001). Wang et al. 2023 showed the fine-tune LR alone moves results by points (LIT_CARDS) [R]. Under G2 I expect criterion gaps of tenths.
- Which channels are kept barely matters in our loop: L1 minus random channels at the agent's widths is +0.13 and +0.23 TEST 5k (§398) [R]. A criterion can therefore matter to SPECTRA only through the allocation it induces under a global ranking.
- What is left is allocation structure, not scores:
  - ranking within isomorphic groups;
  - re-measuring sensitivities between partial cuts at deep budgets, since "iterative pruning performs better at higher ratios" (Janusz et al., in LIT_SHORT_RECOVERY Q1) [R].

  Neither is in the queue.

## 2. Depth and block pruning (avenue 2)

Already covered, not repeated: TAS, 3D pruning, JointPruning, DBP, Pons, Nascimento, LayerPrune, Chen & Zhao, DepthShrinker, two-stage DP, MDP, N2N (`LIT_DEPTH_VS_WIDTH_1DEC.md`), and PRACTISE (`LIT_SHORT_RECOVERY_23NOV.md` Q4). New here: the 2024–2026 language-model work, which holds the only systematic comparisons of block-selection rules, and four CNN papers.

| Work (venue) | Label | Headline | What it would change | Cost; risk | Cheapest deciding test |
|---|---|---|---|---|---|
| SLEB (ICML 2024) | [V] §3.3, Fig. 7 | Removes one block per step. Before each removal it re-scores every remaining block on the current model: the calibration log-likelihood with that block removed (128 WikiText-2 sequences). Its final metric "avoids the removal of a continuous sequence of blocks"; another metric took blocks 3–8 and 10 of OPT-6.7B. Figure only; the comparison does not isolate iteration from the metric | Re-score after each removal, in place of WBLK's fixed lesion order L | About 230 lesion passes on a calibration batch to remove 12 of about 25 blocks of a ResNet-56 [H]. Risk: none beyond one more order | Add "L-iter" (BN statistics re-estimated per pass) as a fifth WBLK order on its 9 groups × 2 seeds (18 cells ≈ 3 GPU-h) |
| Gromov et al. (ICLR 2025) | [V] §3.2, §4.4 | Removes the contiguous run of n layers with the smallest angular distance between its input and output. "Drop the deepest layers, excluding the final layer" is much worse without healing. After healing "the curves nearly lie on top of each other", with the measured rule "marginally" ahead | After a full recovery a positional order should nearly tie a measured one; the measured one matters before recovery | — | Already in WBLK: D (deepest first) against L. Prediction [H]: D − L within ±0.3 after G2 |
| Reassessing Layer Pruning in LLMs (ICLR 2026) | [V] T1, T A; poster page | 25 % of layers removed, LoRA healing, mean zero-shot accuracy on 4 models: reverse order 0.4909–0.5268; perplexity 0.4078–0.4772; block influence 0.3927–0.4948; Taylor 0.2955–0.5073; random 0.2933–0.4635. Reverse order is best on 3 of 4 (Taylor on Gemma2-2B, 0.5073 against 0.5032). At 50 % removed, perplexity beats reverse order on 3 of 4 | The best block rule flips with the depth of the cut, so choose the order per budget by a short recovery, not by one metric | — | WBLK's per-budget read of L, D, S and P answers it for our networks |
| LayerMerge (ICML 2024) | [V] T1–T3 | MobileNetV2-1.0 ImageNet (72.89): layer removal at a 73 % latency budget gives 69.66 at 1.30×; LayerMerge at 55 % gives 72.99 at 1.63×; AMC at 70 % FLOPs gives 72.01 at 1.32× (PyTorch, RTX 2080 Ti, batch 128; 180-epoch fine-tune). ResNet-34 (74.42): LayerMerge-71 % 74.26 at 1.36×, HALP-80 % 73.98 at 1.23× (90 epochs) | Explains §484's MobileNetV2 losses: depth there is cut by dropping activations and merging convolutions, not blocks | Merged kernels are larger, so FLOPs can rise [H]: worth it only under a latency budget | None under FLOPs. With a latency budget: a merge action for MobileNetV2 |
| Wu, Davoodi, Hu (arXiv 2023) | [V] abstract, HTML | Direct-removal (lesion) score; stage-entry blocks exempt. On ResNet-20 (6 valid blocks) the choice is "close to the optimal configuration" from brute force (figures only, no numbers); 50-epoch fine-tune at LR 0.001 | Supports lesion as near-optimal on small ResNets, and our exclusion of stage-entry blocks | — | Brute force is cheap on ResNet-20: all block sets at one budget, 1 seed, judged by the 125-step recovery |
| Sadaqa & Liu (arXiv 2025) | [V] HTML | ResNet-56 C100 (71.28): the criteria remove different blocks (magnitude early ones, feature-map rank deep ones). Narrowing first, then removing blocks, beat the reverse order (feature-map rank, 1 block: 70.67 against 65.70). FLOPs not matched; recipe not stated | We remove blocks first and narrow after; the order is one untested control | Weak evidence (FLOPs not matched) | One WBLK group (ResNet-56 ×4 C100, FLOPs 0.20): blocks first against widths first at equal FLOPs, 2 seeds (4 cells) |

**Also checked.**
- UPDP (AAAI 2024): block pruning with re-parameterisation and progressive training on ResNet-34, MobileNetV2, ConvNeXtV1 and DeiT-Tiny; numbers not read [R: AAAI listing].
- ShortGPT ranks layers by "Block Influence" [V abstract].
- Layer Pruning with Consensus (arXiv 2024; related DOI in IEEE Access, 2025): a vote of similarity metrics, up to 78.80 % of FLOPs removed [V abstract].
- No CNN paper compares lesion, CKA, linear-probe and gradient block scores head-to-head under one recovery [V: none found, as on 1 Dec].

**Which block rule is strongest now [H].**
- Before recovery: a measured lesion, made iterative (SLEB). It costs forward passes only.
- After a long recovery, measured and positional rules nearly tie (Gromov), and the winner flips with the depth of the cut (Reassessing). So the choice of blocks matters less than the share of depth, as §486 and §488 found for our networks [R].
- For SPECTRA: add the iterative lesion to WBLK, and judge orders by the 125-step recovery. DGATE's read points the same way: at FLOPs 0.20 the cut val changes were within 0.7 points on every group (queue row DGATE) [R].

## 3. Recovery recipes (avenue 3)

Already covered, not repeated: learning-rate rewinding, ALLR, one-cycle and large-LR retraining (Le & Hua, Renda, Zimmer, Wang 2023), budgeted training, distillation length on ImageNet, BN recalibration, few-shot recovery (`LIT_SHORT_RECOVERY_23NOV.md` Q1–Q3; LIT_CARDS group 3).

**3.1 What recovery the 2023–2026 comparisons use.**

| Pipeline | CIFAR recovery | ImageNet recovery | Label |
|---|---|---|---|
| SPECTRA (G2) | 100 epochs, LR 0.1 cosine, batch 256, keep last | 90 epochs, LR 0.01, ÷10 at 30 and 60 (DepGraph's flow, §427–§430) | [V draft §4.2]; [R] ImageNet |
| DepGraph (Torch-Pruning `reproduce/main.py` defaults) | 100 epochs, LR 0.01, ÷10 at 60 and 80, batch 128, weight decay 5·10⁻⁴; SL adds 100 epochs (reg 5·10⁻⁴). The README's commands set no epochs, so the defaults apply [H] | 30 SL + 90 fine-tune (repo script) | [V] CIFAR defaults; [R] ImageNet |
| PruningBench | 100 epochs (C100) | 90 | [R LIT_CARDS] |
| OBA (ICLR 2025) | 150 epochs, LR 0.001, ÷10 at 80 and 120, batch 64 | not read | [V App. A] |
| ATO (CVPR 2024) | 300 epochs from scratch, LR 0.1 | 240 epochs from scratch | [V §7] |
| LayerMerge (ICML 2024) | — | 90 (ResNet-34), 180 (MobileNetV2) | [V] |
| Wu et al. (block pruning) | 50 epochs, LR 0.001 | 10 epochs | [V] |
| ModHiFi (NeurIPS 2025); AgenticPruner (2026) | — | 160 epochs, cosine from 0.1, CutMix and Mixup; 100 epochs with KD, weight averaging (EMA), early stop on val | [R LIT_AGENT_UP §7] |

**3.2 Levers not covered before.**

| Work (venue) | Label | Headline | What it would change | Cost; risk | Cheapest deciding test |
|---|---|---|---|---|---|
| Beyer et al., "patient and consistent" (CVPR 2022) | [V] §3.1, T3, App. C | Consistent teaching (one crop for teacher and student) against a fixed teacher, ResNet-50 student on ImageNet: 74.95 vs 73.75 at 30 epochs, 80.08 vs 77.76 at 300, 81.15 vs 78.11 at 1,200. "(relatively) short runs may provide deceptive signal on the best method" | A KD verdict depends on consistency and length. §444 ran 100 epochs at untuned T = 4, α = 0.7 [R] | — | Check whether §444's teacher saw the student's augmented batch [U]. If it used stored logits, §444 tested the weak variant |
| Cho & Hariharan (ICCV 2019); DIST (NeurIPS 2022); Park & No (ECCV 2022) | [V] abstracts | Capacity gap: "small students are unable to mimic large teachers"; stopping the teacher's training early helps. DIST: forcing exact matches to a much stronger teacher "would disturb the training", so match correlations between predictions instead. A pruned teacher can teach better than the unpruned one | §444's split (KD hurt every thin ResNet and helped both MobileNetV2s) is the capacity-gap pattern at FLOPs 0.20 [H] | One recovery per arm plus teacher passes (+30–50 % time [H]). Risk: a KD'd dense control is needed for "honest" [H] | FLOPs 0.20, the 4 thin ResNets, 1 seed: the teacher is the same network's recovered 0.45 plan (a teacher assistant), α 0.3 (4 cells + 4 controls ≈ 1.5–2 GPU-h) |
| Sparse Model Soups (ICLR 2024) | [V] T1, T11 | Averaging m recoveries of one pruned network: structured WRN-20 C100 at 60 % sparsity, 75.34 against the best single run's 74.31 (m = 3, +1.0); ResNet-50 ImageNet, unstructured 90 %, 74.82 against 74.19 (m = 5) | A recovery lever that is orthogonal to the plan and helps agent and rule alike | m× recovery. Risk: the fair control is one m× longer recovery, not shown in the cells read [H] | None for the agent-vs-rule claim; only if absolute numbers matter (Table 1b) |
| Yu, Zhang, Ma (IJCNN 2023) | [V] abstract | The best augmentation strength grows with model size; strong augmentation "can hurt" small models | Keep crop and flip for the 0.20 networks; adopt CutMix or Mixup only after a per-size check | — | None now |
| Label smoothing | [V: none found] | No study of label smoothing during post-pruning recovery was found. Leads: label smoothing hurt the transfer of sparse ImageNet models (Iofinova et al., CVPR 2022), and smoothed teachers distil worse (PrUE) [R: search snippets] | Leave it out | — | None |

**Is our 100-epoch recovery behind? [H]**
- On CIFAR, no. It matches DepGraph's and PruningBench's fine-tune in length. It uses the larger LR that helped across architectures in-house (§251, §262, §289) [R]. It is shorter only than pipelines that add an SL phase or prune inside a from-scratch run, which a one-shot protocol leaves out by design.
- On ImageNet, yes, on recipe strength: the 2024–2026 top rows use 160–240 epochs, CutMix or Mixup, or KD with EMA. For a same-loop comparison it is still the right recipe, and "honest" removes the unpruned network's own +0.78 lift (§430) [R].

## 4. Evaluation methodology (avenue 4)

Already covered, not repeated: Blalock, Liu 2019, Li 2022, PruningBench, Wang 2023, Jin 2022, Le & Hua and oracle pruning (LIT_CARDS group 3); Demšar, the Wilcoxon choice and Holm (`docs/paper/LIT_WILCOXON_COMPETITORS_16NOV.md`).

In-house practice already has:
- disjoint val and TEST halves, keep-last, a dense control (honest), and calls registered before any GPU time;
- paired seeds, a bootstrap over networks, Wilcoxon with Holm, and W2's EQUIVALENT (a 95 % interval inside ±0.3);
- a per-image McNemar test on the ImageNet rows, and measured GPU speed (§395) [R].

| Work (venue) | Label | Headline | What it would change | Cost; risk | Cheapest deciding test |
|---|---|---|---|---|---|
| rliable (NeurIPS 2021, outstanding paper) | [V] §1, §3, §4.1–4.3 | "3-10 runs are prevalent"; point estimates mislead. Interquartile mean (IQM, the 25 % trimmed mean); stratified bootstrap ("re-sample runs with replacement independently for each task"); performance profiles; probability of improvement, which "does not account for the size of improvement" | IQM over network × seed beside the mean; performance profiles of agent − rule; P(agent > rule) with a stratified interval | Zero GPU | Recompute §441, §449, §464 and §486 on recorded cells: does any call change? |
| Bouthillier et al. (MLSys 2021) | [V] §1, §2.2, §4.2, App. C | Randomise "as many sources of variation as possible". Bootstrapping the data is the largest source; initialisation is under 50 % of it. Decide by P(A > B) ≥ γ = 0.75; 29 runs give that power at α = β = 0.05 | Our seeds vary the cut and recovery, but the TEST half is one fixed permutation. Add a test-image bootstrap to per-network intervals | Zero GPU | Per-network intervals with images and seeds resampled together |
| Jordan (ICLR 2024) | [V] Fig. 1, §3.2–3.3 | CIFAR-10 ResNet-9 (94.42 %): the run-to-run SD of test accuracy is 0.149 % at 64 epochs, against 0.145 % predicted by independent errors. The SD on the test distribution itself is only 0.033 % | Most run-to-run spread is finite-test-set noise (about 95 % of the variance at 64 epochs [H]). On a 5k half it grows by about √2 [H]. §398 measured an SD of 0.40–0.45 per cell difference [R]; that most of it is test-set noise is [H] | Zero GPU | Per-network statements on 10k with McNemar, as on ImageNet; pooled calls stay on TEST 5k |
| Corani et al. (arXiv 2016); Benavoli et al. (JMLR 2017) | [V] abstracts; rope width [R] | A Bayesian hierarchical model across data sets gives the probability that two classifiers are practically equivalent; the region of practical equivalence (rope) used is (−0.01, 0.01) [R]. Benavoli et al.: "We argue for abandonment of NHST" (null-hypothesis significance testing) | Our ±0.3 LEVEL band is a rope; P(LEVEL), P(AHEAD) and P(BEHIND) are the natural form of "level with the rule" | Zero GPU. Risk: re-reads of old calls are exploratory and must say so | A hierarchical model on §441's cells: P(within ±0.3) |
| Saravanan, Berman, Sober (NBDT 2020) | [R] | On nested data, conventional tests gave false-positive rates above 45 % at a 5 % threshold; a bootstrap applied level by level kept the rate in bound | Our networks nest in families (thin ResNet-20 ×4/×8/×12; ResNet-56 ×4/×8). Resample families, then networks, then seeds | Zero GPU | Recompute the 95 % intervals of the last five calls hierarchically; report which ones widen past zero |
| The Efficiency Misnomer (ICLR 2022) | [V] §2, §3.1, §4 | "always reporting and plotting curves using all available cost indicators"; tie claims to the exact setup; FLOPs reductions from sparsity "do not translate to equally large speed-ups" | Measure the speed of depth-and-width plans (DEPTH, WBLK), not only width plans (§395); add a CPU batch-1 column | Under 1 GPU-h | THRU's script on DEPTH's saved plans at equal FLOPs |
| Lost in Pruning (MLSys 2021) | [V] abstract | Test accuracy alone may not suffice; evaluate pruned networks "well beyond test accuracy" (out-of-distribution data, noise) | An optional robustness column (CIFAR-100-C) for agent against rule at equal FLOPs | Evaluation only, on saved models | — |

**Where a 2026 reviewer would find the protocol weak [H].**
1. **Independence.** The 9 held-out networks come from 4–5 families, so a bootstrap over networks overstates the sample.
2. **Aggregation.** One network can carry a pooled mean (DGATE) [R]. An IQM, a median and a performance profile would show it.
3. **Per-network claims.** Two or three seeds on a 5k half sit inside a run-to-run SD of 0.40–0.45 per difference (§398) [R].
4. **Reuse of the TEST halves** across about 490 registered reads. Registration controls the choice of each read, but the paper's final rows should be read once on the sealed networks (`LIT_SEALED_*`).
5. **One recovery recipe.** Recipes reorder methods (Wang 2023; Le & Hua) [R]. A stronger retraining "compresses the results by equalizing performance" across allocations (Zimmer et al.) [R], so a LEVEL should survive a stronger recipe. A future AHEAD would need a second recipe.
6. **Cost axis.** Speed is measured for width plans only, while the literature's speed wins come from depth.
7. **Scope.** The study is CIFAR-heavy; ImageNet has one architecture and one seed.

## 5. Where we are behind SOTA

| # | Area | State of the art (source) | SPECTRA now | Concrete fix | Cost |
|---|---|---|---|---|---|
| 1 | Deep cuts (about 9×) | A training-time procedure before the cut: DepGraph with SL −3.11 at 8.92× (−5.44 printed without SL) [V reproduce README]; ETP −2.20 at 9.03× [V] | One-shot cut + G2. The rule measured after DepGraph's SL is level with DepGraph (§450) [R]; the agent has never run inside SL | Register "the frozen agent's widths measured after SL", as P7 did for the rule, at VGG-19 C100 8.84× and ResNet-56 C10 2.11× | About 6–12 cells in DepGraph's code, fewer if P7's post-SL networks were kept [U] |
| 2 | ImageNet recipe | 160–240 epochs, CutMix or Mixup, KD + EMA: ATO 76.59 at 0.448 kept [V]; ModHiFi, AgenticPruner [R] | 90 epochs, step LR, one seed (§430) | Caption the gap as recipe-bound and keep honest beside it; optionally one KD + EMA arm at 0.48 with its dense control | 0; or 2 ImageNet runs (about 20 GPU-h each at the ≈ 1,620 img/s in the queue log [H]) |
| 3 | Block choice | Iterative lesion (SLEB) [V] | A fixed lesion order plus positional orders (WBLK) | Add L-iter as a fifth WBLK order | 18 cells ≈ 3 GPU-h |
| 4 | Depth in inverted-residual networks | Merging after removing activations (LayerMerge) [V] | Block removal only; it loses on every MobileNetV2 (§484) [R] | None under FLOPs; a merge action only with a latency budget | Days of development, after a latency budget exists |
| 5 | Same-loop comparators | Isomorphic global ranking [V flag]; Hessian criteria (OBA) [V] | Sensitivity rules, the even cut, LAMP (collapsed) and global magnitude (−4.43 at FLOPs 0.20) (§442) | Isomorphic global ranking as a rule; OBA scores second, if the first is level | About 36 cells ≈ 6 GPU-h per rule |
| 6 | KD in recovery | Consistent, long KD with capacity-gap remedies [V] | Dropped after one untuned setting (§444) | Teacher-assistant KD at FLOPs 0.20 on the thin ResNets; or KD for MobileNetV2 only, registered as a family recipe chosen on val | About 8 cells ≈ 1.5 GPU-h per variant |
| 7 | Statistics | IQM, stratified or hierarchical bootstrap, probability of improvement, performance profiles [V; R] | Mean, sign count, bootstrap over networks, Wilcoxon with Holm | Recompute recent calls hierarchically; report IQM and P(agent > rule) beside | CPU hours |
| 8 | Cost reporting | Every cost indicator, and speed curves [V] | FLOPs, params and GPU speed for width plans (§395) | GPU speed and CPU latency of DEPTH and WBLK plans at equal FLOPs | Under 1 GPU-h |
| 9 | Recipe robustness | Methods reorder when the recipe changes [R] | One recipe for every arm | Re-read one headline pair under a second recipe (200 epochs) on T1's 9 networks, 1 seed | 36 double-length cells ≈ 12 GPU-h |

**Not behind [R; H].**
- CIFAR recovery length and LR (§3.1).
- Keeping the last epoch, not the best one.
- Disjoint val and TEST halves.
- A dense control under the same recovery (honest), as Jin et al. ask.
- A per-image McNemar test on ImageNet.
- Registration before any GPU time.
- A short-recovery judge in line with the field's: Li 2022's 5-epoch screen, LeGR's 200 steps (LIT_SHORT_RECOVERY Q5).

## 6. Ranked top 5

(a) = strengthens the comparator or the agent's menu; (b) = makes our numbers defensible to a 2026 reviewer.

1. **Hierarchical statistics on recorded cells (b).**
   - What: resample families, then networks, then seeds. Report the IQM, performance profiles of agent − rule, and P(agent > rule) beside every pooled call. Make per-network statements on 10k with McNemar.
   - Cost: zero GPU; a reader change.
   - Why first: it answers the weaknesses a reviewer will find first (§4, items 1–3). It may widen some intervals, so label the re-reads exploratory.
2. **An iterative-lesion block order in WBLK (a).**
   - What: SLEB's re-scoring after each removal, with BN statistics re-estimated.
   - Cost: about 3 GPU-h.
   - Why: it is the one block rule with published support that WBLK lacks. If it beats L on val, it becomes the default order of the depth action for rule and agent alike. Prediction [H]: tenths after G2 (Gromov), larger on ResNet-56 at FLOPs 0.20 than on ResNet-20.
3. **Measured speed of depth-and-width plans (b).**
   - What: THRU's script (§395) on DEPTH's and WBLK's saved plans, against width-only plans at equal FLOPs. GPU at batch 1 and 256, plus CPU at batch 1.
   - Cost: under 1 GPU-h.
   - Why: where depth ties on accuracy it may still win on speed. DBP measured 3.86× on CPU for block removal against 1.71× for filters at similar FLOPs (LIT_DEPTH_VS_WIDTH §5) [R].
4. **Isomorphic global ranking as a same-loop rule and menu entry (a).**
   - What: T1's 9 networks × 2 budgets × 2 seeds.
   - Cost: about 6 GPU-h, plus a small change to the gmF code.
   - Why: it is the 2024 fix for global ranking's over-pruning, from DepGraph's first author (LIT_RULE_AND_COMPARATORS §4) [R], and a reviewer will name it. Our own global ranking was level at 0.45 and collapsed at 0.20 (§442) [R]. If the isomorphic version is level with or above the threshold rule anywhere, it joins the menu; if below, it is one more named rule beside the strongest.
5. **The frozen agent inside DepGraph's sparse learning at the deep cell (a, b).**
   - What: as P7 did for the rule, run the agent's widths measured after SL, in DepGraph's code.
   - Cost: about 6–12 cells.
   - Why: it is the only change here that places the agent on DepGraph's own deep-cut procedure, where the rule is already level (§450) [R]. At VGG-19 C100 9×, DepGraph reads −3.11 with SL against −5.44 printed (−5.90 computed) without it [V].

Next after these: teacher-assistant KD at FLOPs 0.20 (behind-table row 6), and a second recovery recipe before any future AHEAD claim (row 9).

## 7. Unverified and not found

- [U] Which recovery LR the brief meant: 0.01, or G2's 0.1.
- [U] Whether isomorphic ranking can reuse Torch-Pruning's code in our loop. Queue row ENV calls gmF an "in-loop structured re-implementation".
- [U] Whether §444's teacher saw the student's augmented batch (consistent teaching) or gave stored logits.
- [U] DepGraph's CIFAR epochs as published. Only the reproduce script's defaults were read; the paper's training logs (`run/`) were not opened.
- [U] Torque's own ResNet-56 row. Two reprints disagree: ETP gives 93.48 → 93.26 at 2.72×, CoSeP 93.48 → 93.76 at 0.465 kept.
- [U] ETP's text, as read, says CIFAR images are resized to 224 × 224. If so, its CIFAR rows are not comparable to 32 × 32 networks. Re-read before quoting ETP.
- [U] The layout of OBA's T3 (two operating points per dataset) is my reading of the extracted table. Its text's −0.79 at 6 % FLOPs disagrees with T3.
- [U] Venues taken from listings only: Torque, LeanFlex-GKP and ATO (the CVF pages refused automated reads), LayerMerge (PMLR listing), UPDP (AAAI listing), Bouthillier et al. (MLSys listing), Efficiency Misnomer (ICLR listing), and the journal version of Corani et al.
- Not found:
  - a CNN head-to-head of block-selection criteria under one recovery;
  - a study of label smoothing during post-pruning recovery;
  - a 2025–2026 CNN pruning benchmark beyond PruningBench;
  - a 2024–2026 allocation-only method above DepGraph at its home cells.

## 8. References

Opened this session unless marked [R]. "(abs)" = the abstract page only.

**Avenue 1**
1. Sun M, Fang Z, Wang J, Jiang J, Kong D, Hu C, Fang Y, Xu R. Optimal Brain Apoptosis. ICLR 2025. arXiv:2502.17941. https://proceedings.iclr.cc/paper_files/paper/2025/hash/8fc129535ce5fc40c4a7bb03c4d33264-Abstract-Conference.html ; https://arxiv.org/html/2502.17941v2 (T2, T3, App. A).
2. Fang et al. Isomorphic Pruning for Vision Models. ECCV 2024. arXiv:2407.04616 [R: LIT_CARDS card]. Torch-Pruning README, https://github.com/VainF/Torch-Pruning (the `isomorphic` flag).
3. Modi SK, Pong LZ, Kuchhal S, Cao Y, Cheng Y, Teo YS, Lin S-W, Li Z. Towards Universal & Efficient Model Compression via Exponential Torque Pruning. arXiv:2506.22015 (v3, 3 Jul 2025; no venue). https://arxiv.org/html/2506.22015 (T1).
4. Gupta A, Bau T, Kim J, Zhu Z, Jha S, Garud H. Torque Based Structured Pruning for Deep Neural Network. WACV 2024. https://openaccess.thecvf.com/content/WACV2024/html/Gupta_Torque_Based_Structured_Pruning_for_Deep_Neural_Network_WACV_2024_paper.html [R: listing; the page refused us].
5. Wu X, Gao S, Zhang Z, Li Z, Bao R, Zhang Y, Wang X, Huang H. Auto-Train-Once: Controller Network Guided Automatic Network Pruning from Scratch. CVPR 2024, pp. 16163–16173 [venue R: CVF listing]. arXiv:2403.14729 (abs); https://ar5iv.labs.arxiv.org/html/2403.14729 (T2, T3, §7).
6. Chen T, Qu X, Aponte D, Banbury C, Ko J, Ding T, Ma Y, Lyapunov V, Zharkov I, Liang L. HESSO: Towards Automatic Efficient and User Friendly Any Neural Network Training and Pruning. arXiv:2409.09085 (v2, 8 May 2025; no venue). Abs and https://arxiv.org/html/2409.09085v2.
7. Chen T, Ding T, Zhu Z, Chen Z, Wu H, Zharkov I, Liang L. OTOv3: Automatic Architecture-Agnostic Neural Network Training and Compression from Structured Pruning to Erasing Operators. arXiv:2312.09411 (abs).
8. Lucas R, Mazumder R. Preserving Deep Representations In One-Shot Pruning: A Hessian-Free Second-Order Optimization Framework (SNOWS). arXiv:2411.18376 (abs; no venue on arXiv).
9. Kurtic E, Frantar E, Alistarh D. ZipLM: Inference-Aware Structured Pruning of Language Models. NeurIPS 2023. arXiv:2302.04089 (abs).
10. Wang X, Rachwan J, Günnemann S, Charpentier B. Structurally Prune Anything: Any Architecture, Any Framework, Any Time. arXiv:2403.18955 (abs: v1 only, no venue).
11. Zhang J, et al. Flexible Group Count Enables Hassle-Free Structured Pruning. CVPR 2025, pp. 4807–4818, doi:10.1109/CVPR52734.2025.00453 [R: listing].
12. Arpit D. TPV: Parameter Perturbations Through the Lens of Test Prediction Variance. arXiv:2512.11089 (comment: ICML 2026) (abs).
13. Liu J, Wang Z, Xiu X, Liu W. Structured Channel Network Pruning with Bi-Sparse Matrix Factorization. arXiv:2611.00566 (abs).
14. Torch-Pruning `reproduce`: https://github.com/VainF/Torch-Pruning/tree/master/reproduce (README result tables and commands); https://raw.githubusercontent.com/VainF/Torch-Pruning/master/reproduce/main.py (argument defaults).

**Avenue 2**

15. Song J, Oh K, Kim T, Kim H, Kim Y, Kim J-J. SLEB: Streamlining LLMs through Redundancy Verification and Elimination of Transformer Blocks. ICML 2024 (arXiv comment). arXiv:2402.09025; https://arxiv.org/html/2402.09025v6 (§3.3, Fig. 7).
16. Gromov A, Tirumala K, Shapourian H, Glorioso P, Roberts DA. The Unreasonable Ineffectiveness of the Deeper Layers. ICLR 2025 (arXiv comment: "ICLR camera-ready version"). arXiv:2403.17887; https://arxiv.org/html/2403.17887 (§3.2, §4.4).
17. Lu Y, Cheng H, Fang Y, Wang Z, Wei J, Xu D, Xuan Q, Zhu Z. Reassessing Layer Pruning in LLMs: New Insights and Methods. ICLR 2026, https://iclr.cc/virtual/2026/poster/10011973. arXiv:2411.15558; https://arxiv.org/html/2411.15558 (T1, T A).
18. Men X, Xu M, Zhang Q, Wang B, Lin H, Lu Y, Han X, Chen W. ShortGPT: Layers in Large Language Models are More Redundant Than You Expect. arXiv:2403.03853 (abs).
19. Kim J, El Halabi M, Ji M, Song HO. LayerMerge: Neural Network Depth Compression through Layer Pruning and Merging. ICML 2024, PMLR 235:23825–23842 [venue R: listing]. arXiv:2406.12837; https://arxiv.org/html/2406.12837 (T1–T3).
20. Liu J, Tang D, Huang Y, Zhang L, Zeng X, Li D, et al. UPDP: A Unified Progressive Depth Pruner for CNN and Vision Transformer. AAAI 2024, 38(12):13891–13899, doi:10.1609/aaai.v38i12.29296 [R: listing].
21. Wu C-E, Davoodi A, Hu YH. Block Pruning for Enhanced Efficiency in Convolutional Neural Networks. arXiv:2312.16904 (no venue). Abs and https://arxiv.org/html/2312.16904.
22. Sadaqa A, Liu D. Compressing CNN models for resource-constrained systems by channel and layer pruning. arXiv:2509.08714 (no venue). https://arxiv.org/html/2509.08714.
23. Mugnaini LG, Duarte CT, Costa AHR, Jordao A. Layer Pruning with Consensus: A Triple-Win Solution. arXiv:2411.14345; related DOI 10.1109/ACCESS.2025.3601042 (abs).

**Avenue 3**

24. Beyer L, Zhai X, Royer A, Markeeva L, Anil R, Kolesnikov A. Knowledge distillation: A good teacher is patient and consistent. CVPR 2022. arXiv:2106.05237; https://ar5iv.labs.arxiv.org/html/2106.05237 (§3.1, T3, App. C).
25. Cho JH, Hariharan B. On the Efficacy of Knowledge Distillation. ICCV 2019. arXiv:1910.01348 (abs).
26. Huang T, You S, Wang F, Qian C, Xu C. Knowledge Distillation from A Stronger Teacher. NeurIPS 2022. arXiv:2205.10536 (abs).
27. Park J, No A. Prune Your Model Before Distill It. ECCV 2022. arXiv:2109.14960 (abs).
28. Zimmer M, Spiegel C, Pokutta S. Sparse Model Soups: A Recipe for Improved Pruning via Model Averaging. ICLR 2024. arXiv:2306.16788; https://arxiv.org/html/2306.16788v3 (T1, T11).
29. Yu M, Zhang L, Ma K. Revisiting Data Augmentation in Model Compression: An Empirical and Comprehensive Study. IJCNN 2023. arXiv:2305.13232 (abs).
30. [R: search snippets] Iofinova E, et al. How Well Do Sparse ImageNet Models Transfer? CVPR 2022, arXiv:2111.13445. PrUE: Distilling Knowledge from Sparse Teacher Networks, arXiv:2207.00586.

**Avenue 4**

31. Agarwal R, Schwarzer M, Castro PS, Courville A, Bellemare MG. Deep Reinforcement Learning at the Edge of the Statistical Precipice. NeurIPS 2021 (outstanding paper). arXiv:2108.13264; https://ar5iv.labs.arxiv.org/html/2108.13264 (§1, §3, §4).
32. Bouthillier X, Delaunay P, Bronzi M, Trofimov A, Nichyporuk B, Szeto J, Sepah N, Raff E, Madan K, Voleti V, Ebrahimi Kahou S, Michalski V, Serdyuk D, Arbel T, Pal C, Varoquaux G, Vincent P. Accounting for Variance in Machine Learning Benchmarks. MLSys 2021 [venue R: proceedings listing]. arXiv:2103.03098; https://ar5iv.labs.arxiv.org/html/2103.03098 (§1, §2.2, §4, App. C).
33. Jordan K. On the Variance of Neural Network Training with respect to Test Sets and Distributions. ICLR 2024, https://iclr.cc/virtual/2024/poster/17783. arXiv:2304.01910; https://ar5iv.labs.arxiv.org/html/2304.01910 (Fig. 1, §3).
34. Corani G, Benavoli A, Demšar J, Mangili F, Zaffalon M. Statistical comparison of classifiers through Bayesian hierarchical modelling. arXiv:1609.08905 (abs; rope width [R]; journal version [U]).
35. Benavoli A, Corani G, Demšar J, Zaffalon M. Time for a Change: a Tutorial for Comparing Multiple Classifiers Through Bayesian Analysis. JMLR 18(77):1–36, 2017. https://jmlr.org/papers/v18/16-305.html (abs).
36. [R: search listings] Saravanan V, Berman GJ, Sober SJ. Application of the hierarchical bootstrap to multi-level data in neuroscience. Neurons, Behavior, Data Analysis, and Theory 3(5), 2020. arXiv:2007.07797.
37. Dehghani M, Arnab A, Beyer L, Vaswani A, Tay Y. The Efficiency Misnomer. ICLR 2022 [venue R: listing]. arXiv:2110.12894; https://ar5iv.labs.arxiv.org/html/2110.12894 (§2, §3.1, §4).
38. Liebenwein L, Baykal C, Carter B, Gifford D, Rus D. Lost in Pruning: The Effects of Pruning Neural Networks beyond Test Accuracy. MLSys 2021 (arXiv comment). arXiv:2103.03014 (abs).
39. Cheng H, Zhang M, Shi JQ. A Survey on Deep Neural Network Pruning: Taxonomy, Comparison, Analysis, and Recommendations. arXiv:2308.06767 (comment: "IEEE TPAMI major revision"; final venue [U]) (abs).

**In-house, read this session.**
- Draft §4.2, lines 440–459.
- Ledger headings only (grep): §160, §395, §444, §450 and §482–§488.
- Queue rows WBLK, COMBO and DGATE, and the ENV and PR entries (grep).
- Headings and the named sections of every earlier scan in this folder, plus `docs/paper/LIT_WILCOXON_COMPETITORS_16NOV.md`.
