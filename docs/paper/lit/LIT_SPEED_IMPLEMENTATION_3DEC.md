# Faster recovery cells: what is proven, what we already use, what to try next (3 Dec 2026)

Compiled 3 Dec 2026 (IST) by the literature subagent under Ido's GO of 3 Dec. Read-only everywhere except this file; no GPU job was run for it.

**Labels.** [V] read at the source in this scan (paper, documentation page or repository README). [R] second-hand: a search snippet, a secondary write-up, or our earlier note `docs/paper/lit/LIT_SHORT_RECOVERY_23NOV.md` (which read its sources then). [c] my arithmetic. [H] my inference. [U] not established. Our own measurements are cited by ledger section (§N): engineering timings or PRELIM reads, never literature.

**Words.**
- A *cell* is one registered evaluation job: load a pretrained network, compute a plan, cut, run the final recovery (the size point, plus the unpruned *origin* control where the study asks for it), then evaluate.
- Recipes in the ledger: *plain* is eager at batch 128. *C* adds GPU crop and flip, mixed precision (AMP) and channels_last at batch 128; *C2* is C at batch 256. *G* is plain with forward and backward replayed as CUDA graphs (*graphed*). *G2* is G at batch 256, the final recovery of record.
- *Packing* means several cells sharing one GPU.
- *Bitwise parity* is §397's DET-EXACT standard: every TEST 5k, val and 10k number equal to 4 decimals, with the same landed widths, params and FLOPs.
- Networks: *thin r56-w4* is ResNet-56 at base width 4, and *r20-w8* is ResNet-20 at width 8.

---

## 1. Verdict in plain English

1. **The proven wins that fit our cells are already in production.**
   - G2 replays forward and backward as CUDA graphs: ×2.49 on DepGraph's ResNet-56, ×3.53 on thin r56-w4 and ×1.04 on VGG-19 C100 at batch 128 (§313). On the cells this gives ×3.26 per fine-tune (G, §317) and ×5.44 with batch 256 (G2 on thin r56-w4, §329).
   - It keeps CIFAR on the GPU, with crop and flip done there.
   - AMP plus channels_last bought nothing (C: ×0.95 at batch 128, §311). torch.compile's `reduce-overhead` mode was slower than our own graph (×1.39 against ×2.49, §313).
2. **The famous CIFAR speed records do not transfer.** airbench reaches 94 % in 3.29 s on an A100, hlb-CIFAR10 under 6.3 s, and FFCV 93 % in 36 s [V]. They get their speed by training a purpose-built network from scratch: about 10 epochs at batch 1024, special initialisation and test-time augmentation [V]. None of this carries over to recovering a fixed pruned network under a fixed recipe without changing results. The part that does carry over, data held on the GPU with augmentation there, we already have.
3. **After graphs, a small network's step is no longer paid in kernel launches.**
   - Doubling the batch nearly doubles the graphed step: ResNet-56 goes from 7.88 to 13.61 ms, thin r56-w4 from 5.35 to 9.09 ms (§313).
   - Thin r56-w4 has 12× fewer parameters, yet is only about 1.5× faster per image (35.5 against 53.2 µs) [c].
   - So the GPU is now busy running many small, poorly filled kernels [H]. The lever left is to give it more independent work at once.
4. **About half of a cell's wall time is outside the fine-tunes [c; H].** A DepGraph ResNet-56 cell takes 18.7–19.1 min with the deterministic flag off (§397). If each fine-tune costs what §313 measured (4.5 min graphed at batch 256), its two fine-tunes (size point and origin) take about 9 of them.
   - A speedup confined to the fine-tune therefore buys at most about 2× per cell.
   - A 75-epoch final buys about ×1.14 per cell, not ×1.33 [c].
   - Packing whole cells overlaps everything, fine-tune and the rest.
5. **Packing is the only change found with 2×-scale potential that should leave every number bitwise identical [H].**
   - Each process runs the same kernels, and under the deterministic flag no kernel is chosen by timing.
   - Without NVIDIA's Multi-Process Service (MPS), kernels from different processes never run at the same moment: the GPU time-slices between them (CUDA guide [V]). Packing then only fills idle gaps.
   - HFTA's Table 5 implies, against one job at a time [c from V]:

     | | PointNet | DCGAN |
     |---|---|---|
     | Concurrent processes | 0.89–1.03× | 2.28–3.66× |
     | MPS | 1.12–3.24× | 2.26–3.46× |
6. **The deterministic flag costs 22–50 % of a cell's wall time** (§397, §401). Keep it for every quoted cell. Which kernels carry this cost is unmeasured; profile before trying to reduce it.
7. **Shorter recovery is a science change, not an engineering one.**
   - Our level tests put 75 epochs inside the budget-safe bars on two families (§334, ×1.31–1.33 on the fine-tune), and 50 epochs outside them (§326).
   - Nobody, us included, has shown that a shorter final keeps the same plan winning.
   - Shorter training ranks less faithfully. Budgeted Training finds Kendall τ 0.70–0.76 at 5–10 % of the budget with smooth schedules; EcoNAS finds Spearman 0.85 at 60 epochs against 0.74 at 35 [V].
   - The order of pruning methods can change with the recovery recipe (Le & Hua [V]). Register any shortening with a paired ranking test (§4, step 3).
8. **Expected total [H].**
   - Small networks: 2–3× more cells per GPU-hour if MPS runs on our nodes, 1.3–1.8× with packing alone.
   - A further ×1.14 per cell from 75 epochs, only if its ranking test passes.
   - 1.1–1.4× on VGG-19-class networks, whose graphed step is arithmetic-bound (§313).
   - Nothing found supports 5× without changing the arithmetic.

---

## 2. What the code does now [V, read this session]

| Item | Where | In production cells | Measured |
|---|---|---|---|
| Final recipe of record (G2): SGD momentum 0.9, weight decay 5e-4, cosine stepped per epoch, gradient clip 1.0, 100 epochs, last epoch kept | `src/ModelHandlers/ClassificationHandler.py:185-516` (`train_model`; clip at `:393` / `:398`); the recipe as in `scripts/bench_final_ft_graph.py:38-40` | lr 0.1 at batch 256 (`SPECTRA_EVAL_FINAL_FT_LR=0.1`, `SPECTRA_EVAL_FINAL_FT_BATCH=256`, e.g. `scripts/_tmp_s21nov_sealed_submit.sh:149`). The brief's lr 0.01 and batch 128 are the code defaults (`src/fortify.py:670-671`, `:704-706`) | §348: G2 SPEED-EQUIVALENT to the plain recipe; the single final recipe |
| CUDA graphs of forward + backward (`torch.cuda.make_graphed_callables`); loss, clip and optimizer step stay eager | `ClassificationHandler.py:33-51` (blockers: AMP, channels_last, distillation, mixup, frozen params, hooks), `:54-108` (`TrainGraph`), `:336-341`; flags `src/fortify.py:709` (final), `:718` (walk), `:1871` (probe reward) | on (`SPECTRA_EVAL_FINAL_FT_CUDA_GRAPH=1`) | §313 bench; §317 ×3.26 per fine-tune; §329 ×5.44 with batch 256 |
| CIFAR train split held on the GPU as padded uint8; crop + flip per batch on the GPU; batches leave normalised on the device | `src/utils.py:1287-1377` (`gpu_ft_aug`, `crop_flip_batch`, `GpuCropFlipLoader`); per-epoch shuffle drawn on the CPU and copied (`:1370`) | on (`SPECTRA_FT_AUG_GPU=1`) | in C, C2, G2 (§311, §329) |
| AMP (fp16 + GradScaler) and channels_last | `ClassificationHandler.py:225-231, 312, 360-361, 373` | off; each blocks the graph | §311: ×0.95 at batch 128 (with GPU crop + flip) |
| TF32 | `a2c_agent_reinforce_runner.py:1362` (`set_float32_matmul_precision('high')`); cuDNN convolutions default to TF32 [V 2.4 docs] | on | — |
| cuDNN autotuner | `a2c_agent_reinforce_runner.py:1370`, on unless the deterministic flag is set | off in recent cells | — |
| Deterministic algorithms: `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `use_deterministic_algorithms(True, warn_only=True)`, `cudnn.deterministic=True`, `benchmark=False` | `src/fortify.py:847-873` | on (`SPECTRA_EVAL_FT_DETERMINISTIC=1`, e.g. sealed submit `:148`) | §397 / §401: DET-EXACT on five nets; +22 to +50 % wall time |
| `torch.optim.SGD`, foreach by default on CUDA in torch 2.4 [V docs] | `ClassificationHandler.py:297` | foreach | — |
| Eval loaders: 4 persistent workers, pinned memory, prefetch 4. The eval-read cache (`SPECTRA_EVAL_CACHE_READS`) replays batches from host memory and needs persistent workers | `src/utils.py:35, 1597-1599, 1381-1450` (the check at `:1444`) | on | — |
| torch.compile | bench only (`scripts/bench_final_ft_graph.py:85-90`); the runner sets `torch._dynamo.config.suppress_errors` (`:1365`) | off | §313: `reduce-overhead` ×1.39, 35.4 s fixed |
| Packing, MPS, CUDA streams, vmap | none in `src/` or `scripts/` | — | — |
| One cell = one job on one GPU (`--gpus`, `scripts/submit.sh:441`); a running cap of 6 GPUs per user (`:21`); 24 GB host RAM per GPU (`:19`); 4–6 CPUs per job | `scripts/submit.sh` | — | — |

**Environment.** Python 3.8.12 and torch 2.4.1 with CUDA 12.1 (`docs/CLAUDE_RESEARCH_HANDOFF.md:847`). Cells run on RTX 4090s.

**Cost now, deterministic flag on** (each cell ran two 100-epoch fine-tunes, size point and origin) [c from §397, §401]:

| Network | Minutes per cell | Cells per GPU-hour |
|---|---|---|
| DepGraph ResNet-56 | 25.5–25.8 | about 2.3 |
| r20-w8 C100 | 7.0–7.1 | 8.5 |
| VGG-19 C100 | 19.9 | 3.0 |
| MobileNetV2 ×1.4 | 41.0 | 1.5 |
| DenseNet-100 | 109.0 | 0.55 |

---

## 3. Techniques, one row each

Column 2 gives each source's own setting (hardware, model), not ours.

| Technique | Reported speedup, source | We use it? | Expected for our cells [H] | Determinism | Cost | Cheapest test |
|---|---|---|---|---|---|---|
| **A. Recipes and data** | | | | | | |
| GPU-resident data, augmentation on the GPU | airbench's loader runs inside its timed 3.29 s; code note: "It's faster to load+process uint8 data than to load preprocessed fp16 data" [V]. Page's final script loads data to the GPU, about 15 s on an A100 [R: K. Jordan gist, 20 Dec 2023] | yes, `utils.py:1287-1377` | none left | a different random stream from the CPU loader; DET-EXACT with it on (§397, §401) | done | — |
| airbench recipe (patch-whitening and identity init, Lookahead, multi-crop test-time augmentation, alternating flip, 9.9 epochs at batch 1024) | 94 %: 18.3 s → 3.83 s on an A100; torch.compile then 3.29 s (−14 %), with compilation taking "up to several minutes" [V arXiv 2404.00498 §3]. README: 94.01 % in 2.59 s with the Muon optimizer, torch 2.4.1 on a 400 W A100 [V] | no | not applicable: changes the network, initialisation, schedule and augmentation | changes results | — | — |
| hlb-CIFAR10 | 94 % in "<6.3 seconds on a single A100" [V README] | no | not applicable (a purpose-built network) | — | — | — |
| FFCV | CIFAR-10 93 % in 36 s on one A100; ImageNet ResNet-50 "75% in only 20 mins on a single machine" [V README, abstract] | no | none on CIFAR (data is already on the GPU); ImageNet only | — | — | — |
| NVIDIA DALI | moves CPU preprocessing (decode, augmentation) to the GPU; no number on its landing page [V] | no (an ImageNet setup script exists) | none on CIFAR | — | — | — |
| **B. PyTorch level** | | | | | | |
| CUDA graphs, forward + backward | Mask R-CNN 1.70× (272 GPUs), BERT 1.12× (4,096 GPUs); a graphed backbone 31 → 6 ms; "eliding CPU overhead is the main benefit" [V PyTorch blog, 2021] | yes | done: ×2.49 / ×3.53 / ×1.04 (§313) | after one step, gradients and BatchNorm buffers differ by 0.0 (§313) | done | — |
| Whole-step capture (loss, clip and SGD step inside the graph) | the docs' example captures `optimizer.step()` inside `torch.cuda.graph` [V]. Torch 2.4's SGD documents `lr` as a float and has no `capturable` [V], so the cosine lr needs a re-capture per epoch or an lr held in a device tensor | no; `TrainGraph` graphs forward and backward only | ≤1.1×: the graphed step looks GPU-bound (step time grows with batch, §313); more only if a profile shows CPU gaps | bitwise if the same kernels and scalars run; a device-tensor lr changes rounding | 1–2 days | the profile in §4, step 0 |
| Mixed precision (AMP) | "up to 3x" on Volta and newer [V tuning guide]; "Small networks may be CPU bound, in which case mixed precision won't improve performance" [V AMP recipe] | flag exists, off | ~1.0×, as measured eagerly (§311); bf16 under the graph untested [U] | numerics change; GradScaler's step syncs the CPU, which is "prohibited during capture" [V] | small (bf16 needs no scaler) | G0 bench (`scripts/bench_final_ft_graph.py`) with bf16 |
| channels_last | "over 22%" with AMP on ResNet-50; 8–35 % on Volta over a model list [V tutorial]; "meant to be used in conjunction with AMP" [V tuning guide] | flag exists, off | ~1.0× eagerly (§311); untested under the graph; might help BatchNorm over few channels [H] | numerics change; whether every NHWC kernel has a deterministic version [U] | small (lift the blocker) | G0 bench with the blocker lifted, flag on |
| cuDNN autotuner | picks kernels by timing; "different algorithm may be selected for different runs" [V tuning guide, 2.4 randomness notes] | off under the flag | the gain is part of the flag's 22–50 % cost | breaks repeats [V]; the likely source of the 0.42–0.76-point spread between repeat runs without the flag (§397 [H]) | — | the flag-on / flag-off profile (§4, step 0) |
| Fused SGD | available in 2.4; foreach is the CUDA default; order of preference "fused -> foreach -> for-loop" [V] | foreach | ~1.0×: the optimizer is a small share of a graphed step | a different kernel, so not bitwise with current rows [H] | one argument | G0 bench |
| torch.compile | PyTorch 2.0 page: 163 models; training 21 % faster at fp32 and 51 % at AMP on an A100, less on desktop GPUs [V]. ASPLOS 2024 abstract: 1.41× training geometric mean on an A100 over 180+ models [R snippet] | no | negative to small: every plan is a new architecture, so every cell recompiles; measured ×1.39 with 35.4 s fixed, against our graph's ×2.49 (§313) | bitwise equality with eager not guaranteed; no Inductor deterministic mode in the 2.4 docs [V absent; later versions R] | medium | none needed |
| DataLoader workers, pinned memory, fewer `.item()` syncs | tuning guide [V] | eval loaders use 4 workers; training syncs once per epoch (`ClassificationHandler.py:413`), evaluation once per batch (`:172-174`) | trivial; under packing, cut workers to avoid k × 8 worker processes | eval loaders are unshuffled, but the eval-read cache needs persistent workers (`utils.py:1444`) | trivial | inside the packing parity cell |
| **C. Several runs per GPU** | | | | | | |
| Several processes per GPU, no MPS | CUDA guide: "A kernel from one CUDA context cannot execute concurrently with a kernel from another CUDA context. The GPU may time slice to provide forward progress to each context" [V]. HFTA Table 5 implies, against one job at a time: PointNet 0.89–1.03×, DCGAN 2.28–3.66× (V100, RTX 6000, A100) [c from V] | no | 1.3–1.8×: overlaps the non-fine-tune half and CPU gaps; little inside the graphed fine-tune | same kernels, no timing-based choice under the flag, so bitwise expected [H] | about a day: a wrapper job runs k cells with one run directory each, resubmits per job, and must fit 24 GB host RAM per GPU | bench at k = 1, 2, 4, then one parity cell (§4, step 1) |
| MPS inside our own job | lets "kernel launches from different processes to run concurrently"; useful "when each application process does not generate enough work to saturate the GPU"; Linux only [V]. HFTA Table 5 implies, against one job at a time: PointNet 1.12–3.24×, DCGAN 2.26–3.46× [c from V] | no | 2–3× on small nets; ~1.1× on VGG-19 C100 | same kernels, so bitwise expected [H]. Do not cap SMs per client (`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`), which could change shape heuristics [H]. A fatal fault in one client moves the server to FAULT [V] | half a day on top of the row above. A single user starts it without root [V], but "Only one instance of the nvidia-cuda-mps-control daemon should be run per node" [V], so ask HPC. RTX 4090 support is not documented [U]; one forum report runs MPS on a 4090 [R] | 10-min smoke: start the daemon in a job, run two clients |
| CUDA streams, or one graph holding several models, in one process | kernels on different streams of one context can overlap; "Once captured, the graph may be replayed on any stream" [V] | no | like MPS, without its operations risk [H] | same kernels, so bitwise expected [H] | large: one cell per process is built into the runner (StaticConf singleton, configuration by environment flags) | only if MPS is unavailable |
| Horizontal fusion (HFTA) or `torch.func.vmap` over stacked models | HFTA: up to 15.1× against one job per accelerator; on GPUs 2.42–11.50× against no sharing and 1.25–4.72× against MPS [V]. vmap tutorial: 1.25 ms → 583 µs for ten small models, inference only [V] | no | only for identical shapes (seed replicates of one plan, masked plans in agent-training rewards); 2–5× plausible [H] | "mathematically equivalent transformations" [V], but different kernels, so not bitwise [H]. BatchNorm running statistics are unsupported under vmap [V] | weeks | prototype on the bn8 reward, if agent training becomes the bottleneck |
| **D. Budget** | | | | | | |
| 75 instead of 100 epochs | ours: BUDGET-SAFE on one-shot ResNet-56 (−0.100) and walked thin (−0.075) at ×1.31–1.33 (§334). At 50 epochs −0.350 / −0.220; at 25 epochs ResNet-56 −0.565, HARM (§326) | no | ×1.33 on the fine-tune, about ×1.14 per cell [c] | changes results; a level test is not a ranking test | registration only | the paired ranking test (§4, step 3) |
| Batch 512, lr scaled | ours: ×3.65 at −0.48 (§314) | no | not result-neutral | — | — | — |
| Successive halving (ASHA) for screening | "scales linearly with the number of workers" [V abstract] | no | screening only (agent training, plan menus), never the quoted final | — | — | — |

---

## 4. Recommended stack, in order

Each step is checked before the next. "The same cell" means a registered cell run on the current tree with the deterministic flag on.

**0. Measure where the time goes (zero GPU, or one short job).**
- From existing logs and run records, split cell wall time into stages. `logging_utils.stage` logs each stage's duration, and the runner prints `Run finished in`. Do this for DepGraph ResNet-56, r20-w8 C100, VGG-19 C100, MobileNetV2 ×1.4 and DenseNet-100. Explain DenseNet-100's 109 min first.
- Profile 50 graphed G2 steps (`torch.profiler`) on thin r56-w4, DepGraph ResNet-56 and VGG-19 C100, with the flag on and off. Read the GPU-busy fraction, the kernels per step, the top kernels, and which kernels carry the flag's cost.
- This sets what packing can buy. If the GPU is less than half busy outside the fine-tune, packing pays even without MPS [H].

**1. Pack k cells per GPU job, as separate processes.**
- A wrapper sbatch starts k registered cells in the background, each with its own run directory and log, and waits on all of them.
- Keep the deterministic flag, so the autotuner stays off.
- Lower `SPECTRA_DATALOADER_WORKERS`, raise `--cpus-per-task`, and watch MaxRSS against the 24 GB host limit per GPU.
- *Parity:* the two cells of §397 (the frozen fs32-reward agent T6-fs at params 0.45, seed 42, G2, on DepGraph ResNet-56 and r20-w8 C100), run solo and packed at k = 2, then 4. Pass: bitwise parity on both the size point and the origin.
- *Throughput:* cells per hour at k = 1, 2, 4. Expected ×1.3–1.8 [H].

**2. Add MPS inside the job.**
- Only if a 10-minute smoke shows the 4090 node accepts a user daemon, and HPC agrees to one daemon per GPU job. Use job-local `CUDA_MPS_PIPE_DIRECTORY` and `CUDA_MPS_LOG_DIRECTORY`, and no thread cap.
- *Parity:* step 1's test, packed under MPS against solo.
- *Throughput:* k = 2, 4, 8 per family, to find each family's knee. Expected ×2–3 on the small nets [H].

**3. A 75-epoch final: only after steps 1–2, and only as a registered science change.**
- Re-run one completed study's agent arm and strongest-rule arm (all its networks, three seeds) at 75 epochs, with cosine decayed to zero over the 75.
- Call it equivalent only if both hold:
  - (a) the paired change in Δ(agent − rule) at 10k is within ±0.15, and its 95 % interval lies inside ±0.30 (the SPEED-EQUIVALENT bar of §311 and §348);
  - (b) per network, the arm order at 75 epochs agrees with the order at 100 epochs at least as well as two 100-epoch seeds agree with each other.
- 75-epoch rows never mix with 100-epoch rows.

**4. Optional, bench first: channels_last (fp32), then bf16, under the graph.**
- Adopt only through a registered SPEED-EQUIVALENT test (±0.30 at 10k over at least 8 pairs). Never mix these rows with current ones.

**Not recommended:**
- torch.compile: it recompiles for every plan (§313).
- Batch 512: −0.48 (§314).
- Dropping the deterministic flag for quoted cells.
- DALI or FFCV for CIFAR, and airbench's recipe.
- vmap fusion for the quoted final.

---

## 5. Shorter recovery that preserves ranking: the evidence

| Source | Setting | Finding | Label |
|---|---|---|---|
| Budgeted Training (Li, Yumer, Ramanan, ICLR 2020), App. A.1, Table A | 79 ResNet-18-derived architectures, CIFAR-10, trained from scratch; small budget against the full one (linear schedule) | Kendall τ at 0.5 % / 1 % of the budget: 0.27–0.35 / 0.38–0.48; at 5 %: 0.67–0.74; at 10 %: 0.69–0.76. "Smooth-decaying schedules like linear and cosine can more accurately predict the true rank" | [V] |
| EcoNAS (CVPR 2020), §3.3, Table 4 | 50-network zoo; reduced channels, resolution, samples and epochs | "the rank consistency improves with more training epochs and/or more training samples"; Spearman 0.85 at 60 epochs against 0.74 at 35, at the same reduced width and resolution | [V] |
| Le & Hua (ICLR 2021), Table 1, §4, conclusion | soft-filter-pruned ResNet-56 on CIFAR-10, one-cycle recovery | 30 % pruned: 92.57 / 93.00 / 93.18 at 50 / 100 / 200 epochs; 40 %: 92.19 / 92.23 / 92.78. "Pruning algorithms should be compared in the same retraining configurations." Random pruning beats L1 with plain fine-tuning, but loses to L1 "when using identical retraining techniques" | [V] |
| Zimmer et al. (ICLR 2023), App. C.2 | ResNet-50 ImageNet, several allocation methods | a stronger recovery "compresses the results by equalizing performance" | [R: LIT_SHORT_RECOVERY_23NOV] |
| Minitron (2024) | pruned language models, light retraining | rankings change for about 300 steps, then settle; one flips before 200 | [R: same note] |
| EagleEye (ECCV 2020) | BatchNorm recalibration only, MobileNetV1 ImageNet | Kendall 0.458–0.679 against fine-tuned accuracy | [R: same note] |
| Ru et al., speedy performance estimation | NAS search spaces | early-stopped validation accuracy "may correlate poorly with fully trained performance"; a training-speed measure ranks better | [V abstract] |
| Ours, §452 | candidate plans, CIFAR-100, 21 networks | a gentle 2-epoch recovery ranks plans with τ-b +0.518 against the 100-epoch TEST; replicate rows of the same plans agree at +0.545 | ledger |
| Ours, §349 | the agent's own plans on r56-w4 | the 100-epoch final cannot rank them: ceiling ρ +0.23 at params kept 0.6 and −0.22 at 0.8 | ledger |
| Ours, §318 / §326 / §334 | the final at 25 to 200 epochs, ResNet-56 and thin families | 50 epochs budget-safe under recipe C (§318) but not under G (§326); 75 epochs safe on both families (§334) | ledger |

**Reading [H].**
- At 75 epochs the level stays inside the budget-safe bars on two families (§334). No source, ours included, shows that the same plan still wins.
- When two plans are close, even the 100-epoch final cannot pick a stable winner (§349, and §452's ceiling). The quantity to protect is the pooled paired difference across networks and seeds, not a per-cell winner.
- If a shorter final is adopted, decay cosine to zero over the new budget (Budgeted Training); never truncate the 100-epoch schedule. Test it as in §4, step 3.

---

## 6. Determinism: what each speedup does to bitwise repeats

- **Keeps bitwise parity** [H until §4, steps 1–2, show it]: packed processes; MPS with no SM cap; CUDA streams in one process; CUDA graphs (shown in §313).
  - Condition: the deterministic flag stays on, so no kernel is chosen by timing. Concurrency then changes when kernels run, not what they compute.
  - Caveat [H]: without the autotuner, cuDNN's choice can still depend on free workspace memory, so give every packed cell the same memory headroom.
- **Repeatable run to run, but not equal to current rows:** AMP or bf16, channels_last, fused SGD, a whole-step graph with a device-tensor lr, vmap or HFTA fusion, torch.compile (its 2.4 docs describe no deterministic mode [V]). Each needs a registered equivalence test and its own rows.
- **Breaks repeats:** the cuDNN autotuner, which "may select different algorithms on subsequent runs, even on the same machine" [V].
- **Scope:** PyTorch states that "Completely reproducible results are not guaranteed across PyTorch releases, individual commits, or different platforms" [V]. DET-EXACT holds on the RTX 4090 with this software stack (§401). Packed and solo runs must use the same GPU type and the same tree.

---

## 7. Not verified, or open

- MPS on the GeForce RTX 4090 is not covered by the NVIDIA pages read [U]; there is one Folding@home user report [R]. The cluster's GPU compute mode, and whether a per-job daemon is allowed, are also [U].
- David Page's myrtle.ai posts return 404, so his numbers come from secondary sources [R].
- The PyTorch 2 paper's PDF was not machine-readable here; its abstract numbers come from a search snippet [R].
- HFTA's appendix (ResNet-18 and MobileNetV3 results) was not read. The concurrent-process and MPS ratios assume that Table 5 divides one HFTA peak throughput by each baseline's own peak [H].
- Inductor's deterministic mode appears in later PyTorch docs per a search snippet [R]. It is absent from the 2.4 page [V].
- The share of a cell outside the fine-tunes is my estimate from §313 and §397 [c; H]. §4, step 0 measures it.
- The cluster's maximum CPUs per GPU job is [U].
- 15 web searches; about 35 pages fetched. Three pages failed: the myrtle.ai post (404), web.archive.org (blocked), and the PyTorch 2 PDF (binary).

---

## 8. References (read 3 Dec 2026 unless stated)

1. K. Jordan. 94% on CIFAR-10 in 3.29 Seconds on a Single GPU. arXiv 2404.00498, v2 of 5 Apr 2024. https://arxiv.org/abs/2404.00498 [V: abstract; HTML §1, §2, §3.1–3.7, §5.3 Table 4, App. E]
2. KellerJordan/cifar10-airbench, README (271 commits; no date shown). https://github.com/KellerJordan/cifar10-airbench [V]
3. tysam-code/hlb-CIFAR10, README (22 commits; no date shown). https://github.com/tysam-code/hlb-CIFAR10 [V]
4. D. Page. How to Train Your ResNet (myrtle.ai, 2018–19). Not reachable (404). [R: K. Jordan's gist of 20 Dec 2023, https://gist.github.com/KellerJordan/a3cd4b76c531420d8033ece025bc3e9c ; J. Wind's post, https://johanwind.github.io/2022/12/28/cifar_94.html , via search]
5. G. Leclerc et al. FFCV: Accelerating Training by Removing Data Bottlenecks. arXiv 2306.12517 (21 Jun 2023; CVPR 2023 per the README citation [R]). https://arxiv.org/abs/2306.12517 ; https://github.com/libffcv/ffcv [V]
6. NVIDIA DALI user guide, landing page (Git SHA 3c14d03). https://docs.nvidia.com/deeplearning/dali/user-guide/docs/index.html [V]
7. V. Nguyen, M. Carilli et al. Accelerating PyTorch with CUDA Graphs. PyTorch blog (2021; page updated 15 Nov 2024). https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/ [V]
8. PyTorch 2.4 documentation: CUDA semantics (CUDA Graphs, TF32), https://docs.pytorch.org/docs/2.4/notes/cuda.html ; torch.optim.SGD, https://docs.pytorch.org/docs/2.4/generated/torch.optim.SGD.html ; Reproducibility, https://docs.pytorch.org/docs/2.4/notes/randomness.html ; torch.use_deterministic_algorithms, https://docs.pytorch.org/docs/2.4/generated/torch.use_deterministic_algorithms.html ; torch.func and BatchNorm, https://docs.pytorch.org/docs/2.4/func.batch_norm.html [V]
9. PyTorch tutorials: Channels Last (V. Fedyunin), https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html ; AMP recipe (M. Carilli), https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html ; Performance Tuning Guide (S. Migacz), https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html ; Model ensembling, https://docs.pytorch.org/tutorials/intermediate/ensembling.html [V]
10. PyTorch 2.0 overview page, https://docs.pytorch.org/get-started/pytorch-2.0/ [V]. J. Ansel et al. PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation. ASPLOS 2024, DOI 10.1145/3620665.3640366 [R: abstract via search snippet]
11. NVIDIA Multi-Process Service: When to Use MPS, https://docs.nvidia.com/deploy/mps/when-to-use-mps.html ; Architecture, https://docs.nvidia.com/deploy/mps/latest/architecture.html ; Common Tasks, https://docs.nvidia.com/deploy/mps/latest/common-tasks.html [V]. A Folding@home forum report of MPS on a 4090, https://forum.foldingathome.org/viewtopic.php?p=370807 [R: search snippet]
12. CUDA C++ Programming Guide 12.6, §3.2.8.2 Concurrent Kernel Execution and §3.2.8.7 CUDA Graphs. https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/ [V]
13. Slurm Generic Resource (GRES) Scheduling: MPS management and sharding (both need administrator configuration; sharding "does not fence the processes running on the GPU"). https://slurm.schedmd.com/gres.html [V]
14. S. Wang, P. Yang, Y. Zheng, X. Li, G. Pekhimenko. Horizontally Fused Training Array (HFTA). MLSys 2021; arXiv 2102.02344 v3. https://arxiv.org/abs/2102.02344 [V: abstract; ar5iv §1, §4, Table 5]
15. G. Gilman, R. J. Walls. Characterizing Concurrency Mechanisms for NVIDIA GPUs under Deep Learning Workloads. Performance 2021; arXiv 2110.00459. [V abstract: no fine-grained preemption, weak prioritisation, no contention-aware block placement]
16. M. Li, E. Yumer, D. Ramanan. Budgeted Training: Rethinking Deep Neural Network Training Under Resource Constraints. ICLR 2020; arXiv 1905.04753. [V: App. A.1 Table A, Table 2]
17. D. Zhou et al. EcoNAS: Finding Proxies for Economical Neural Architecture Search. CVPR 2020; arXiv 2001.01233. [V: §3.3, Table 4]
18. D. H. Le, B.-S. Hua. Network Pruning That Matters: A Case Study on Retraining Variants. ICLR 2021; arXiv 2105.03193. [V: Tables 1, 2, 14; §3.4, §4, conclusion]
19. L. Li et al. A System for Massively Parallel Hyperparameter Tuning (ASHA). MLSys 2020; arXiv 1810.05934. [V abstract]
20. B. Ru et al. Speedy Performance Estimation for Neural Architecture Search. arXiv 2006.04492 (NeurIPS 2021 [R]). [V abstract]
21. From `docs/paper/lit/LIT_SHORT_RECOVERY_23NOV.md` (read at source on 23 Nov): Zimmer, Spiegel, Pokutta, ICLR 2023; Renda, Frankle, Carbin, ICLR 2020; EagleEye, ECCV 2020; Minitron, arXiv 2407.14679. [R here]

Ledger sections used (our engineering timings and PRELIM reads): §311, §313, §314, §317, §318, §326, §329, §334, §348, §349, §397, §401, §452.
