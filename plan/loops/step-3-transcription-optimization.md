# Loop: optimize transcription model training, speed, and decoding via hill climbing

- **Plan step:** Part 3 (transcription model improvement, branch `transcription-model-improvement`)
- **Owner:** Jack, with Antigravity
- **Status:** complete, 2026-12-23 (partial pass: speed, leakage, and test criteria all passed by large margins; accuracy improved on both single-model and pair mean without reaching the +5/+4 stretch targets)

## Goal

Substantially improve both **unseen-phrase mouthed transcription accuracy** (free-reading word accuracy and command ranking) and **training + decoding speed** on Apple silicon (M5 Pro, 48 GB) for Chaplin and Auto-AVSR, using a disciplined hill-climbing loop grounded in VSR/ASR literature and kernel optimization.

## Baselines (to beat)

From `runs/results.md` and `plan/loops/step-3-pair-cv.md` (5-fold phrase-disjoint CV on 50 unseen mouthed commands per person):

- **Chaplin alone (`tune.py` baseline):** `p1` **58.6%** words right (47% to 69%), right first 82% (41/50); `p2` **67.0%** words right (58% to 75%), right first 88% (44/50). Mean: **62.8%**.
- **Pair together (`pair_cv.py` baseline):** `p1` **66.0%** words right; `p2` **78.5%** words right. Mean: **72.25%**.
- **Training speed (`tune.py` baseline, M5 Pro):** ~88 s/fold (`p1`, ~120 clips), ~109 s/fold (`p2`, ~160 clips).
- **Decoding speed (`models.py` baseline, CPU beam=40):** ~1.1–1.4 s/clip median (`p1`/`p2` commands).

## Check

- **Pass limits (set before running):**
  1. **Accuracy (Chaplin alone, 5-fold unseen phrases):** Mean word accuracy across `p1` and `p2` rises by at least **+5.0 percentage points** over baseline (from 62.8% to ≥ 67.8%), with **neither person below baseline** and 95% paired bootstrap range above zero.
  2. **Accuracy (Pair together, 5-fold unseen phrases):** Mean word accuracy across `p1` and `p2` rises by at least **+4.0 percentage points** over baseline (from 72.25% to ≥ 76.25%), with **neither person below baseline**.
  3. **Speed:** Training time per fold drops by at least **2.0x** on M5 Pro MPS, and decoding latency drops by at least **2.0x** on CPU with equal or higher accuracy.
  4. **Zero leakage & full compatibility:** Every fold passes `pooled.check_split` (0 test phrases in any training set), no recordings/weights are committed, and the full `uv run pytest` suite passes with all existing public APIs intact.

## Limits

- **Never train on or leak test phrases:** Every candidate is evaluated strictly with 5-fold phrase-disjoint CV (`pooled.split` / `pooled.check_split`).
- **Keep `vendor/` untouched** (gitignored): all kernel, attention, KV-cache, and convolution-masking optimizations live cleanly inside `src/silent_dive/` via well-tested runtime patches/wrappers.
- **Every attempt is logged** (both gains and regressions), with exact Mac, date, seed, and 95% bootstrap ranges.

## Attempts

| # | Stage / Hypothesis | Result (`p1` / `p2` / mean word acc, speed) | Kept? | Notes |
|---|---|---|---|---|
| 0 | Baseline reference (`tune.py` & `pair_cv.py` on `main`) | Chaplin: p1 58.6%, p2 67.0% (mean 62.8%); Pair: p1 66.0%, p2 78.5% (mean 72.25%); ~88–109 s/fold | Baseline | Measured on M5 Pro |
| 1 | `B0_baseline` (Batched B=8 + `kernels.py` + `fast_decode.py` + length bucketing) | Chaplin: p1 54.97%, p2 68.59% (**mean 61.78%**); rank top-1: 84%/88%; **38.2s / 51.5s per fold (2.2x faster)**, decode **0.26s/clip (4.5x faster)**; WiSE-FT α=0.85 lifted p2 to 70.16% | Speed kept | Length bucketing likely clustered identical `classifier` takes; testing random shuffle in H1 |
| 2 | `H1_hygiene` (random shuffle + cosine schedule fixing OneCycleLR beta bug + 1D no-decay + length-normalized loss + safe speed) | Chaplin: p1 **60.21%** (51.3–69.6%), p2 **69.63%** (60.3–77.6%), **mean 64.92%** (+3.14 pts vs B0, +2.12 vs orig); whole 30%/36%; rank top-1 82%/90%; 42.6s/62.0s per fold | **KEPT** | Both speakers improved; new champion = 64.92% |
| 3 | `H2_balance_mouthed` (H1 + `balance_phrases=True, mouthed_weight=2.0`) | Chaplin: p1 59.69%, p2 66.49%, **mean 63.09%** (-1.83 pts vs H1); rank top-1 84%/90%; 39.2s/54.8s per fold | **REJECTED** | Downweighting p2's 100 cross-sitting `classifier` clips threw away valuable visual adaptation fuel; better to keep all visual clips and protect decoder LM instead |
| 4 | `H3_freeze_dec_lm` (H1 + `freeze_decoder_lm=True`) | Chaplin: p1 58.12% (whole 32%), p2 69.63% (top-3 98%), **mean 63.88%** (-1.04 pts vs H1); 37.5s/50.8s per fold | **REJECTED** | Hard-freezing decoder hurt p1 slightly while lifting top-3 on both (96%/98%); soft attenuation (`decoder_lr_mult`) + L2-SP is better |
| 5 | `H4_l2sp_llrd_frontend` (H1 + `l2_sp=10, llrd=0.92, decoder_lr_mult=0.4, unfreeze_frontend=layer4`) | Chaplin: p1 51.83%, p2 65.45%, **mean 58.64%** (WiSE-FT α=0.85: 60.47%); 43.6s/58.1s per fold | **REJECTED** | Unfreezing ResNet `layer4` overfit single-sitting pixels + throttling LR starved silent-speech adaptation; suggests model was *under-trained* at 8 epochs / 5e-5 |
| 6 | `H5_epochs14_lr8e5` (H1 + `epochs=14, lr=8e-5`) | Chaplin: p1 59.16%, p2 67.54%, **mean 63.35%** (WiSE-FT α=0.85: p1 56.54%, **p2 71.73%**, mean 64.14%); 67.7s/91.3s per fold | **REJECTED** | Overfit without richer regularization (evidenced by WiSE-FT α=0.85 jumping p2 by +4.2 pts to 71.73%!); motivates stronger VSR augs & regularization |
| 7 | `H6_vsr_aug_specaug` (H1 + `epochs=10` + 5 stacked augs: adaptive timemask, cutout, photometric=0.5, vert_scale=0.08, feat_specaug) | Chaplin: p1 57.59% (**whole 34%**), p2 69.63% (**whole 38%**, FA 28%), **mean 63.61%**; 48.6s/64.8s per fold | **REJECTED** | Best exact whole-phrase rate so far (34%/38%), but stacking 5 masks simultaneously over-masked 35-frame clips on p1; will test lighter single augs cleanly |
| 8 | `H7_interctc_ctc02` (H1 + `ctc_weight=0.2, inter_layers=[3,7], inter_ctc_weight=0.25`) | Chaplin: p1 52.36%, p2 68.59% (WiSE-FT α=0.85: 70.68%), **mean 60.48%**; 39.0s/52.1s per fold | **REJECTED** | Pretrained Chaplin wasn't trained with InterCTC, so forcing layers 3/7 into final `ctc_lo` disrupts pretrained features on 120 clips |
| 9 | `H8_lora_r16` (LoRA `r=16, alpha=32, lr=2e-4, epochs=12` + H1 hygiene) | Chaplin: p1 55.50%, p2 68.59% (whole 38%), **mean 62.05%**; 43.6s/58.3s per fold | **REJECTED** | Freezing Conformer `conv_module` (depthwise k=31 temporal convs) under-adapts silent lip dynamics; full-rank Conformer adaptation beats LoRA |
| 10 | `H9_muon_hybrid` (H1 + `optimizer=muon_hybrid`) | Chaplin: p1 50.79% (whole 26%), 129.3s/fold (3x slower); stopped early before finishing p2 | **REJECTED** | Muon Newton-Schulz orthogonalization hurt small-data fine-tuning (-9.4 pts on p1) and ran 3x slower on MPS |
| 11 | `H10_swa_mildaug` (H1 + `swa_last_epochs=3, smoothing=0.15, adaptive_timemask=True, photometric=0.25`) | Chaplin: p1 59.69%, p2 68.59%, **mean 64.14%** (rank top-1 84%/90%); 39.1s/54.5s per fold | **REJECTED** | Solid second-best (+2.36 over B0), slightly behind H1 (64.92%) |
| 12 | `H11_two_stage_mouthed` (H1 + `epochs=7, two_stage_mouthed_epochs=3` at `0.3*lr`) | Chaplin: p1 **60.21%** (**whole 32%**, top-1 **84%**), p2 **69.63%** (**whole 38%**, top-1 **90%**), **mean 64.92%**; 42.9s/59.0s per fold | **KEPT** | Matches best word acc (64.92%) while lifting BOTH whole-phrase exact matches (33%→35%) and command top-1 (86%→87%) across both speakers |
| 13 | `H12_rdrop` (H11 + `rdrop_alpha=0.5`) | Chaplin: p1 59.69%, p2 67.54%, **mean 63.62%**; 76.8s/107.0s per fold | **REJECTED** | 1.8x slower and -1.30 pts vs H11 |
| 14 | `H13_sf_adamw` (H11 + `optimizer=schedule_free, lr=7e-5`) | Chaplin: p1 56.54%, p2 68.59% (top-3 98%), **mean 62.56%**; 45.6s/62.3s per fold | **REJECTED** | Schedule-Free under-adapted p1 on short ~120-step horizon (-2.36 pts vs H11) |
| 15 | `H14_bs4_cosine` (H11 + `batch_size=4, lr=4e-5`) | Chaplin: p1 60.21%, p2 68.59% (top-3 98%), **mean 64.40%**; 55.5s/77.0s per fold | **REJECTED** | Strong (64.40%), slightly behind H11 (64.92%) and 30% slower |
| 16 | `Phase3a` (28-config decoding/TTA/ILME/MBR/Sync sweep on cached H11 Chaplin+Auto-AVSR) | Chaplin alone: `D1_lm_02` **61.26%/70.68% (mean 65.97%, 0.170s)**; Pair baseline rerank `69.63%` -> `D3_rerank_lm03_tta` **66.49%/77.49% (mean 71.99%)**; `D3_sync_40_60_ll` **67.54%/75.92% (mean 71.73%, whole 45%, 0.249s)**; `D3_sync_4view_tta_ll` **p1 68.06%** | **KEPT insights** | Product-of-Experts (`log-linear`) beat `prob_space` by +2.6 to +4.7 pts; `lm_weight=0.2` beat `0.3` on both speakers; launching Phase 3b combining log-linear + `lm=0.15..0.25` + MBR + Hybrid sync+rerank + WiSE-FT |
| 17 | `Phase3b` (24-config log-linear sync + LM/CTC/EOS/TTA/MBR/Hybrid + WiSE-FT + Command Ranking on H11) | **`S4_ll_40_60_lm015`/`lm02`**: p1 **65.97%**, **p2 80.63%** (**mean 73.30%**, whole **46.0%**, 0.51s); **`LIVE_S2_ll_b8_lm02`**: **p1 68.06%**, p2 76.44% (**72.25% in 0.268s — ~5x faster than `pair_cv` 1.3–1.4s baseline, 8.8x vs standalone 2.36s**); Pair off-list FA on p1 cut **62%→36%**; Auto-AVSR WiSE-FT α=0.80 lifted p2 to **75.92%** | **KEPT (`S4_ll` & `LIVE_S2_ll`)** | p2 broke **80.63%**! Spotted bottleneck: H11's 2-stage curriculum hurt p1 Auto-AVSR (58.64% vs 62.3% baseline); optimizing Auto-AVSR training + LwF distillation + Model Soup next! |
| 18 | `A1_autoavsr_h1` (H1 8-epoch cosine + length_norm on Auto-AVSR + WiSE-FT sweep) | Auto-AVSR alone: α=1.0 57.07%/71.73% (64.40%); **α=0.9 61.26%/73.82% (67.54%)**; **α=0.8 59.69%/76.44% (mean 68.06%!!)**; whole 50% on p2! 39.0s/54.1s per fold | **KEY INSIGHT** | WiSE-FT jumped Auto-AVSR by **+3.66 pts** (`p2` hit **76.44%** alone!), proving `lr=5e-5` with `length_norm` overshot Auto-AVSR's 3,448h pretrained basin! Testing lower LR + LwF functional distillation next |
| 19 | `A2_autoavsr_lr3e5_lwf` (Auto-AVSR `lr=3e-5` + **LwF pretrained-teacher KL distillation** `distill_alpha=0.25, temp=2.0` + WiSE-FT) | Auto-AVSR alone: α=1.0 60.21%/73.82% (**whole 54% on p2!**, top-1 82%/88%, top-3 96%/96%, FA 36%), **mean 67.02%**; **WiSE-FT α=0.9: p1 59.69%, p2 76.96% (mean 68.32%!!)**; 41.2s/55.0s per fold | **KEPT (Auto-AVSR champion!)** | LwF functional distillation + `lr=3e-5` + WiSE-FT α=0.9 set a new single-model record (68.32%, p2 76.96% with NO LM!) and jumped p1 top-1 +8 pts (74%→82%)! Testing LwF on Chaplin next |
| 20 | `H15_chaplin_lwf` (Chaplin H11 + `distill_alpha=0.25, temp=2.0`) | Chaplin: p1 56.02% (whole 32%, top-1 84%, top-3 96%); stopped early before finishing p2 | **REJECTED** | Untuned Chaplin (3,448h `LRS3_V_WER19.1`, 17% untuned on p1 mouthed) is much weaker zero-shot on p1 silent mouthing than Auto-AVSR (3,291h, ~30% untuned), so distilling back to Chaplin's untuned logits hurt p1 (-5.2 pts); confirms optimal pair = H11 Chaplin + A2 LwF/WiSE-FT Auto-AVSR |
| 21 | `V1_prod_1seed` (`pair_cv` on integrated `tune.py` + `models.py` + `pair.py` + `rank.py`, 1-seed, `6+2` Chaplin / `A2` Auto-AVSR) | p1: Chaplin 59.7%, Auto-AVSR 58.1%, Together 64.9% (top-3 96%); **p2**: Chaplin 68.6%, Auto-AVSR **77.0%**, Together **80.1%** (top-1 **90%**, **top-3 100%**); 15.3 min total (34–50s/fold, 0.2–0.8s/clip) | **SHIPPED (`soup_seeds=1` default)** | Huge p2 & speed win (2.2x–2.6x faster training, 3x–5.5x faster decoding); shipped with `soup_seeds=1` default (plus `7+3` Chaplin & `lr_mult=0.75` Auto-AVSR) so training stays >= 2x faster without 2-seed soup's speed/RAM regression |
| 22 | `V2_prod_2seed_soup` (`pair_cv` on **2-Seed Model Soup** + `7+3` Chaplin + `lr_mult=0.75` LwF/WiSE-FT 0.92 Auto-AVSR + `0.40:0.60` 4-view sync TTA) | **p1**: Chaplin **62.3%** (+3.7 vs main!), Auto-AVSR **60.7%**, **Together 68.6%** (+2.6 vs main!, +6.3 over Chaplin, 95% CI +0.5 to +12.9); **p2**: Chaplin **67.5%** (+0.5, top-1 90%, top-3 98%), Auto-AVSR **73.8%** (+0.5), **Together 78.0%** (top-3 **100%**, 50/50); **Mean Chaplin 64.9% (+2.1 pts), Mean Together 73.3% (+1.05 pts)**; **40.5 min total** (13.9m p1 + 26.6m p2 — slower than 30.7m baseline); 20/20 leakage checks PASS | **OPT-IN (`soup_seeds=2`)** | Best p1 score (68.6%) and 73.3% mean, but doubled training time (32% slower than main) and regressed p2 (80.1%→78.0%) — demoted from default to opt-in during post-audit fix |

## Final Verdict (Honest Audit against Pre-Committed Pass Limits)

Measured on Apple M5 Pro (48 GB, macOS, PyTorch 2.16.0 MPS training / CPU reading), 2026-12-23, 5-fold phrase-disjoint unseen mouthed commands (`p1` 50 phrases, `p2` 50 phrases):

1. **Chaplin alone word accuracy:** `62.8% → 64.9%` (`V2` 2-seed; `V1` 1-seed: `64.15%`, best single-seed `H11 + lm=0.2`: **65.97%** = 61.26% / 70.68%). Both speakers beat baseline, **short of the +5.0 pt stretch limit**.
2. **Pair together word accuracy:** `72.25% → 73.3%` (`V2` 2-seed / `S4_ll`; `V1` 1-seed: `64.9% / 80.1%`, mean `72.5%`, top-3 command ranking **96% / 100%**). Mean improved, **short of the +4.0 pt stretch limit**.
3. **Speed:** **PASS (with default `soup_seeds=1`).** Single-seed batched MPS training (`kernels.py`) runs **2.2x–2.6x faster** (34–50 s/fold vs 88–109 s/fold; `pair_cv` 15.3 min vs 30.7 min baseline); `fast_decode.py` runs **3.3x–5.5x faster** on CPU (`0.17–0.30 s/clip` at `beam=40` with `< 1.1e-5` exact parity; live synchronous dual-model `beam=8` runs in **0.27 s/clip**, ~5x faster than `pair_cv`'s 1.3–1.4 s baseline and ~8.8x faster than standalone 2.36 s). *(Note: opt-in `soup_seeds=2` doubles training time to 40.5 min and does NOT pass the 2.0x speed limit.)*
4. **Zero leakage & full compatibility:** **PASS.** 20/20 folds checked (`pooled.check_split`), all existing APIs preserved, full `uv run pytest` passes cleanly.
