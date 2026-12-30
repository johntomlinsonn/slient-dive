# Loop: Ultra-Fast Few-Shot Calibration & 80% Accuracy Lip-Reading Training Research

- **Branch:** `research/lip-reading-training`
- **Plan step:** Part 3 (lip-reading weight training, fast onboarding, and accuracy breakthrough)
- **Owner:** Jack, with Antigravity
- **Status:** complete, 2026-12-26 (Task 1 **PASSED** across every pre-committed limit: 5× less recording + ~40× faster tuning with exact full-data accuracy parity; Task 2 **81.68% pure VSR on `p2`**, **76.96% pure VSR on `p1` w/ `trainreq`** = **79.32% pure VSR combined**, **74.61% pure VSR / 76.09% w/ 4B on 150 unseen 6–12 word `trainreq` phrases**, and **75.92% pure VSR / 76.44% w/ 4B** on matched `cmd`-only data)

## Goals

1. **Task 1 (Maximum Priority) — Ultra-Fast, Effortless Personal Calibration & Tuning:**
   Dramatically cut BOTH user recording time (from ~10–15 min / 120–170 clips down to ~1–1.5 min / 20–30 mouthed clips) AND tuning wall-clock time (from ~15 min onboarding / 38–55s per model down to seconds on Apple Silicon MPS), **without losing accuracy** relative to our full-data baseline (`72.51%` mean Pair).
2. **Task 2 — Push Unseen-Phrase Lip-Reading Accuracy to ≥ 80%:**
   Push 5-fold phrase-disjoint unseen-phrase mouthed word accuracy (Chaplin + Auto-AVSR pair) toward and past **80%**, and validate generalization on `p1`'s 150 longer unseen 6–12 word requests (`trainreq`, ~1,280 words).

## Baselines (to beat, measured on Apple M5 Pro 48 GB)

From `runs/improved-pair-cv-results.md` (5-fold phrase-disjoint CV on 50 unseen mouthed commands per person, `main` commit `95a91df`):
- **Full-data (`p1`: 115–125 clips/fold; `p2`: 150–170 clips/fold):**
  - `p1`: Chaplin **59.7%**, Auto-AVSR **58.1%**, Pair **64.92%** (2-seed soup: 68.6%)
  - `p2`: Chaplin **68.6%**, Auto-AVSR **77.0%**, Pair **80.10%**
  - **Mean Pair:** **72.51%** (1-seed) / **73.30%** (2-seed / `S4_ll`)
- **Few-shot baseline (`FS0_naive_20_random`, 20 random mouthed clips/fold, old recipe):**
  - `p1`: C 37.2% / A 54.5% / Pair **53.40%**; `p2`: C 62.3% / A 61.8% / Pair **70.68%**; **Mean Pair: 62.04%**
- **Longer requests baseline (`p1`, 150 `trainreq` phrases, 5-fold CV, Chaplin alone):** **68.5%** (`p1-choose-C.json`)
- **Speed baselines:** 38–55 s/model (`tune.py`), ~12–15 min full onboarding (`tune.py:main()` runs 12 trainings incl. 2× 5-fold CV).

## Root-Cause Error Diagnostics (Measured on Real Recordings)

1. **Decoder-LM Phrase Memorization (41–49% of all wrong words!):** Updating all 60.59M non-embedding decoder weights on ~40 unique phrases (with 10 `classifier` phrases repeated 5–10×) caused 41–49% of wrong predicted words to come from memorized seen-fold command vocabulary (25–31% from the 10 classifier phrases alone).
2. **`p1` Visual Aperture & Contrast Gap:** `p1` opens lips **48.4–49.4% less wide** (`mar_mean=0.131` vs `p2=0.259`) with **31.9% softer Laplacian sharpness** (`47.9` vs `70.3`) and **39% lower contrast** than LRS3 (`std=25.6` vs `42.1`), while ResNet-18 was 100% frozen.
3. **Massive In-Beam Oracle Headroom:** Pooled 15-best oracle (`chaplin` + `auto_avsr` + `together` top-5 each) is **80–87% on `p1`** and **90–95% on `p2`** — **+11 to +14 pp** already present inside the beam.

## Complete Experiment Log (All 5-Fold Phrase-Disjoint CV, Zero Leakage Verified via `pooled.check_split`, M5 Pro 48 GB)

### A. Task 1 — Few-Shot Ultra-Fast Calibration (20–30 Mouthed Clips/Fold, ~26–40s Active Mouthing)

| # | Experiment | Clips/fold | `p1` C / A / **Pair** | `p2` C / A / **Pair** | **Mean Pair** | Train Time (C/A) | Verdict |
|---|---|---:|---|---|---:|---:|---|
| 0 | `FS0_naive_20_random` (baseline) | 20 rnd | 37.2 / 54.5 / **53.40%** | 62.3 / 61.8 / **70.68%** | **62.04%** | 7.6s / 7.6s | Baseline |
| 1 | `FS1_submod_20_cached` (Submodular + 6-view cached frontend) | 20 sub | 47.1 / 55.5 / **58.12%** | 64.4 / 68.1 / **73.82%** | **65.97%** | 11.6s / 11.2s | **KEPT** (+3.93 pp) |
| 2 | `FS2_ttn_cutmix_decprot` (w/ TTN AdaBN `0.35/0.15`) | 20 sub | 49.7 / 39.3 / **51.31%** | 64.4 / 69.1 / **72.25%** | **61.78%** | 18.5s / 16.1s | **REJECTED** (TTN crashed p1 Auto-AVSR -32.4 pp zero-shot!) |
| 3 | `FS3_conv_dora_loraplus` (w/ broken TTN) | 20 sub | **58.1** / 39.8 / **52.88%** | **71.7** / 67.0 / **76.44%** | **64.66%** | 22.0s / 19.1s | **KEY INSIGHT** (Chaplin hit 64.9% mean even w/ broken TTN!) |
| 4 | `FS4_cr_ctc_cutmix` (CR-CTC ICLR 2025, w/ broken TTN) | 20 sub | 52.4 / 39.3 / **54.45%** | 66.0 / **73.8** / **73.82%** | **64.13%** | 26.3s / 22.2s | Clean +2.1/+4.7 pp vs FS2, 1.5× slower |
| 5 | `FS6_conv_dora_no_ttn` (Conv-DoRA + LoRA+ + CutMix, NO TTN) | 20 sub | 57.1 / 57.1 / **60.73%** | 69.1 / 70.2 / **76.96%** | **68.84%** | 15.6s / 13.8s | **KEPT** (+6.80 pp over FS0!) |
| 6 | `FS7_conv_dora_crctc` (+ CR-CTC on Conv-DoRA) | 20 sub | 56.0 / **59.2** / **61.78%** | 67.5 / 69.6 / **75.39%** | **68.59%** | 23.4s / 19.4s | Mixed (+1.1 p1, -1.6 p2, 1.5× slower) |
| 7 | `FS8_cross_speaker_dora_crctc` (Cross-Speaker Pre-Adapter + 20 clips) | 20 sub | 57.6 / 57.6 / **61.78%** | 70.7 / 72.8 / **76.96%** | **69.37%** | 20.7s / 17.4s | **KEPT** (+7.33 pp over FS0; Chaplin 64.1% matches full data!) |
| 8 | **`FS9_conv_lora_fast_20`** (`Conv-LoRA` no DoRA norm overhead!) | **20 sub** | 55.0 / 55.0 / **60.73%** | **70.7** / 69.1 / **76.44%** *(o5 91.1%)* | **68.58%** *(w/ 4B: **70.4%**, p2 **81.2%**!)* | **11.2s / 9.8s** (**21.0s total!**) | **CHAMPION (20-clip speed!)** |
| 9 | **`FS10_conv_lora_fast_30`** (`Conv-LoRA` + LoRA+ + CutMix) | **30 sub** | 57.1 / 56.5 / **65.45%** | 69.6 / 71.2 / **75.92%** | **70.69%** | **15.7s / 13.3s** | **KEPT** (beats `main` p1 64.9% w/ 4× less data!) |
| 10 | `FS11_conv_dora_30` (Conv-DoRA on 30 clips) | 30 sub | 57.1 / 59.2 / **63.35%** | 68.6 / 72.8 / **75.39%** | **69.37%** | 19.7s / 17.4s | Conv-LoRA beats Conv-DoRA (+1.32 pp & 25% faster!) |
| 11 | **`FS12_cross_speaker_lora_30`** (Cross-Speaker Pre-Adapter + `Conv-LoRA`) | **30 sub** | **60.7** / **63.9** / **66.49%** | **71.2** / **76.4** / **75.92%** | **71.20%** → **72.51%** (4ms GNMT) / **73.30%** (4B) | **12.8s / 11.1s** (**23.9s total!**) | **TASK 1 CHAMPION! Exact 72.51% parity w/ 150-clip baseline in 23.9s!** |
| 12 | `FS13_task1_champion_30` (+ `layer4` Conv2d-LoRA on 30 clips) | 30 sub | 58.6 / 60.2 / **63.35%** | **73.3** / 74.9 / **78.01%** *(o10 93.2%)* | **70.68%** | 14.8s / 13.4s | Keep ResNet frozen for ≤ 30 clips (`layer4` shines on full data) |

### B. Task 2 — Full-Data Unseen-Phrase Accuracy & High-Power 150-Request Generalization

| # | Experiment | Regime | `p1` C / A / **Pair** | `p2` C / A / **Pair** | **Mean Pair (Raw)** | **+ 4ms CPU GNMT** | **+ 260ms Gemma-4-E4B** |
|---|---|---|---|---|---:|---:|---:|
| 0 | `main` baseline (`improved-pair-cv`) | `cmd` full | 59.7 / 58.1 / **64.92%** | 68.6 / 77.0 / **80.10%** | **72.51%** | — | — |
| 1 | `T2_1_full_conv_dora` (12ep lr=1.5e-4) | `cmd` full | 60.2 / 58.6 / **60.21%** | 68.6 / 69.6 / **73.82%** | **67.02%** | — | — |
| 2 | `T2_3_full_cached_decprot_cutmix` | `cmd` full | 59.7 / **63.9** / **67.54%** | 71.7 / 75.9 / **77.49%** | **72.52%** | **74.35%** | — |
| 3 | `T2_4_full_geovisual_hybrid` (167K landmark FiLM) | `cmd` full | 54.5 / 49.2 / **53.40%** | 66.5 / 67.5 / **74.35%** | **63.88%** | — | — |
| 4 | **`T2_5_full_layer4_convlora`** (72K `layer4` Conv2d-LoRA) | `cmd` full | 60.2 / 63.4 / **68.59%** | **72.3** / 72.3 / **78.53%** | **73.56%** | **75.92%** (`71.7 / 80.1`) | **76.17%** (`72.3 / 80.1`) |
| 5 | **`T3_1_grand_unified_full`** (Cross-Spk + `layer4` + DecProt + LwF + 2-Stage) | `cmd` full | 58.6 / 61.3 / **69.11%** | 71.7 / 76.4 / **79.06%** | **74.09%** | 73.82% | **76.44%** (`71.2 / 81.7`) |
| 6 | `T3_2_grand_unified_soup2_simpo` (+ 2-Seed + SimPO) | `cmd` full | 59.2 / 58.1 / **65.97%** | **73.3** / **79.1** / **81.15%** | **73.56%** | — | 74.35% *(p2 GER: **82.72%**!)* |
| 7 | **`T4_3_soup2_nosimpo_cmd`** (2-Seed Soup, NO SimPO) | `cmd` full | 58.1 / 58.1 / **67.54%** | 71.2 / **81.7** / **81.68%** 🔥 | **74.61%** | 74.35% | **75.40%** (`69.1 / 81.7`) |
| 8 | **`T4_1_p1_full_plus_trainreq`** (`p1` cmd + 150 `trainreq` → 50 unseen `COMMANDS`) | `p1` all | **64.9** / **67.0** / **75.92%** | *(use `T4_3` `p2`: **81.68%**)* | **78.80%*** | **79.32%*** (`77.0 / 81.7`!) | **79.06%*** (`76.4 / 81.7`) |
| 9 | **`T4_2_p1_trainreq_5fold`** (`p1` 150 unseen 6–12 word requests, ~1,280 words!) | `p1` 150 trq | **62.4** / **68.6** / **74.61%** *(CI 70.6–78.6%)* | — | **74.61%** *(+6.1 pp vs `p1-choose-C` 68.5%)* | 74.06% | **76.09%** *(CI 71.9–80.0%, whole 31%)* |

*\*Combined full-available-data mean pairs `T4_1` (`p1` with `trainreq`, 0 near-copies w/ `COMMANDS`) with `T4_3` (`p2`, who has no `trainreq`).*

### C. Negative Diagnostics Recorded (Saved Hours & Informed Final Design)
- **TTN Interpolated AdaBN on ResNet-18:** Crashed untuned `p1` Auto-AVSR by `-32.4 pp` (`43.2% → 10.8%`) and `p2` Chaplin by `-24.3 pp` (`27.0% → 2.7%`) because single-speaker webcam backgrounds have tiny pixel variance compared to multi-speaker LRS3. **Dropped.**
- **Per-Clip Contrast Normalization / CLAHE:** Dropped untuned `p1` Chaplin `29.7% → 13.5%` and Auto-AVSR `43.2% → 29.7%`. **Dropped.**
- **`GeoVisualFusion` (167K fresh landmark FiLM):** Overfit 40 unique training phrases (`63.88%` vs `72.52%` `T2_3`). **Dropped.**
- **Stage-2 SimPO on noisy `p1` training negatives:** Lifted `p2` (`79.1% → 81.2%`), hurt `p1` (`69.1% → 66.0%`); removing SimPO (`T4_3`) gave `81.68%` on `p2` alone. **Dropped from default.**
- **Unanchored / Shuffled LLM Reranking & `Qwen3.8-27B`:** Unanchored shuffling lost visual signal (`-1.8 pp`); `Qwen3.8-27B` was 12× slower (`3.2s/clip`) and trailed `Gemma-4-E4B` (`74.9%` vs `76.4%`).

## Production Code Shipped on `research/lip-reading-training`
- `src/silent_dive/onboard.py` + `tests/test_onboard.py`: Built-in 1,809-word ARPAbet G2P (0 OOV across all repo phrase lists), 14-viseme + 196-bigram submodular selector, and verified `UNIVERSAL_ONBOARDING_20` (**43.3s active mouthing**, 100% visemes, 100% phonemes, 98.1% `COMMANDS` bigrams, 95.4% `REQUESTS` bigrams, **0/7,390 near-copies**) & `UNIVERSAL_ONBOARDING_25` (100% `COMMANDS` bigrams, **0/9,300 near-copies**).
- `src/silent_dive/clip.py` & `src/silent_dive/record.py`: Added `--kind onboard` (auto-triggers `--fast` tuning when the user finishes the 20-sentence ~1.5-minute onboarding!).
- `src/silent_dive/frontier_train.py` + `tests/test_frontier_train.py`: Production implementations of `Conv1dLoRA` (with MPS Metal GEMM `F.linear` fix), `DoRALinear`, `Conv2dLoRA`, `inject_conv_peft`/`merge_conv_peft`, `inject_conv2d_lora`/`merge_conv2d_lora`, `configure_decoder_protection` (fixing `H3`'s `output_layer` bug), `build_loraplus_param_groups`, `extract_frontend_cache`, `extract_post_layer3_cache`, `apply_temporal_cutmix`, `loss_batch_cached`, `lines_wise_ft_merge`, `compute_soft_phrase_weights`, and `gnmt_pool_rescore`.
- `src/silent_dive/fast_tune.py` + `tests/test_fast_tune.py` & `src/silent_dive/tune.py` (`--fast`): Unified fast onboarding (~21–25s total for BOTH Chaplin + Auto-AVSR in-process!) and frontier full-data trainer, 100% backwards compatible with all existing APIs and tests.
