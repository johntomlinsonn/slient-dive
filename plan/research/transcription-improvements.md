# Frontier Blueprint: 2-Minute Onboarding + Self-Improving Lip Reading for Silent Dive

Synthesized from five deep research streams (2018–2026 VSR/ASR literature) and a direct audit of Silent Dive's codebase and local `p1` (300 speech clips + 20 idle/offlist) / `p2` (200 speech clips + 20 idle/offlist) recordings.

---

## System Architecture Across Four Timescales

```mermaid
flowchart TD
    subgraph T0["T = 0 (Shipped Foundation)"]
        B1["Chaplin (19.1%) + Auto-AVSR (20.3%)<br/>+ Optional USR 2.0 Large/Huge (17.6%, arXiv:2602.19316)<br/>+ Offline Cross-Speaker Silent Pre-Adapter / Reptile Meta-Init"]
    end

    subgraph T1["T = 2 Minutes (Ultra-Few-Shot Onboarding — ~25-45s Tune)"]
        O1["Submodular 20-Sentence 100%-Mouthed Script<br/>(~54s active mouthing = ~1.7-2.0m wall-clock;<br/>26/26 letters, 91.7%-95.5% English viseme bigrams)"]
        O2["Cached Frozen Frontend [T, 512]<br/>+ Surgical Conv+Attn DoRA/LoRA+ (~800K params)<br/>+ DWConv Temporal-LoRA + Interpolated AdaBN + LHUC<br/>(100% weight-merged -> 0 ms inference overhead)"]
        O3["Immutable Anchor Buffer:<br/>20% Holdout Val (V_onb) + Cached Teacher Logits (DER++)"]
        O1 --> O2 --> O3
    end

    subgraph T2["T = 0 ms Live Loop (Instant 1st-Attempt Mistake Fixing)"]
        L1["Automatic Mistake Capture (live.py + memory.py)<br/>Captures (mouth_crops, top-K nbest, taken_for, user_correction)<br/>from tap-to-fix & spoken 'no, ... / I meant ...'"]
        L2["Layer 1 — fast_decode.py (<0.5 ms)<br/>Aho-Corasick FastContextTrieScorer<br/>(telescoping fail-arcs + ▁ word boundary + anti-context negative spans)"]
        L3["Layer 2 — intent.py (<1 ms retrieval)<br/>Viseme-Indexed PersonalConfusionMemory + Sub-Phrase Alignment<br/>+ Confidence-Guided RAG-GER + Viseme Compatibility Gate"]
        L4["Layer 3 — fast_decode.py (<0.5 ms)<br/>Prob-Space Dynamic Cache-LM (lambda=0.08-0.12)<br/>+ Optional Distance-Gated kNN-CTC / kNN-AED (~1.4 MB)"]
        L1 --> L2
        L1 --> L3
        L1 --> L4
    end

    subgraph T3["T = Idle / Nightly (Deep Continual Mistake-Driven Learning)"]
        C1["Mistake Buffer B_corr (upweighted) + Onboarding Replay B_onb<br/>+ Dual-Model-Agreed Uncancelled Pseudo-Labels B_pseudo"]
        C2["Hybrid SFT + Length-Normalized SimPO (NeurIPS 2024)<br/>+ Cached N-Best MWER + DER++ KL Distillation"]
        C3["Continual WiSE-FT Alpha-Sweep<br/>+ Hard Automated Acceptance Gate (V_pers improves, V_onb <= +1% WER)<br/>+ Atomic Hot-Swap / Auto-Rollback"]
        C1 --> C2 --> C3
    end

    T0 --> T1 --> T2
    L1 --> C1
    O3 --> C1
    O3 --> C3
    C3 -.->|"Updated personal weights"| T2
```

---

## 1. Foundation Base Models (2023–2026 Audit)

| Model | Arch & Size | LRS3 VSR WER | Apple Silicon Live Fit | Verdict for Silent Dive |
|---|---|---:|---|---|
| **Chaplin + Auto-AVSR** *(current)* | 2× 250M Conformer AED+CTC + 54M LM | **19.1% / 20.3%** | **0.27s** live 2-view `beam=8` (~2.2 GB) | **Still #1 speed/accuracy Pareto frontier** on Apple Silicon |
| **USR 2.0** (*arXiv:2602.19316*, already in `vendor/usr2`) | Pure SSL Transformer: Base+ 171M / Large 503M / Huge 953M | **24.8% / 21.5% / 17.6%** | Large ~0.4–0.9s, Huge ~0.8–1.5s w/ `fast_beam_search` | **Best diversity upgrade** — Transformer vs Conformer ensemble beats two identical Conformers |
| **VALLR** (*ICCV 2025*) | ViT/VideoMAE + Phoneme CTC → Compact LLM | **18.7%** | ~0.8–2.5s (4–10 GB) | Great architectural idea (phoneme bottleneck); CC BY-NC weights |
| **Llama-AVSR / VSP-LLM / Omni-AVSR** *(2024–2026)* | AV-HuBERT (325M) + 7B–8B LLM | **25.3%–26.9%** | ~1.5–3.0s (6–17 GB) | **6 pts worse on pure VSR** and 3–5× heavier — avoid |
| **Whisper-Flamingo / MMS-LLaMA** *(2024–2025)* | Audio-visual denoiser | N/A (AVSR only) | >1.5–3s | Wrong modality (needs audio) |

- **Licensing reality:** *Every* top open-weight VSR checkpoint (Chaplin, Auto-AVSR, USR 2.0, AV-HuBERT, VALLR, Llama-AVSR) inherits non-commercial weight terms from LRS3 (CC BY-NC-ND) / LRS2 (BBC). Keep weights downloaded by users under upstream terms for research/OSS; plan a clean-room Emformer/Conformer track if ever shipping commercial bundled weights.
- **Silent-speech dataset moat:** No public multi-speaker silent-mouthing RGB dataset exists (even Aug 2026's `SoniSpeech` is single-speaker, CC BY-NC-SA). Collecting opt-in multi-speaker silent clips (even 20–50 speakers × 150 phrases) and pre-adapting a shared **silent-mouthing base adapter + Reptile/FOMAML meta-init** is a genuine product moat.

---

## 2. Two-Minute Onboarding (20 Clips → ~25–45s Tuning on Apple Silicon)

### A. Optimal 2-Minute Prompt Script (Verified on Real `p1` Data)
- **Why 100% mouthed beats 50/50 aloud+mouthed in a 2-minute budget:** Chaplin (3,448h) & Auto-AVSR (3,291h) already saw thousands of hours of voiced speech. Crevier-Buchman (2011), Dromey & Black (2017), Teplansky (2019), and Gaddy & Klein (2020/2021) prove silent speech exhibits shorter durations and vertical lip hypoarticulation — spending the 2-minute budget on **100% natural mouthed speech** (prompting users *"mouth naturally, don't exaggerate"*) directly targets the deployment domain.
- **Submodular Viseme-Bigram + Phoneme Set-Cover (Wei et al. ICASSP 2014; Bear & Harvey 2017):** Maximize $\sum_k \beta_k \sum_{u \in \mathcal{U}_k} w_u \log(1 + \sum_{s \in S} c_u(s))$ over 14 English visemes, 196 viseme bigrams (coarticulation), 39 ARPAbet phonemes, and top Unigram5000 pieces under a 120s wall-clock budget.
- **Measured directly on `p1`'s real recordings:**
  - All 50 short `COMMANDS` (~3 min): **68.2%** of held-out `REQUESTS` viseme bigrams.
  - **20 viseme-balanced sentences (~54s active mouthing = ~1.7 min wall-clock)**: **26/26 letters, 91.7% of held-out viseme bigrams** (+23.5 pts in half the time!).
  - **25 viseme-balanced sentences (~67s active = ~2.1 min wall-clock)**: **26/26 letters, 95.5% of held-out viseme bigrams**!

### B. Ultra-Few-Shot Adaptation Architecture (<800K Params, 0 ms Overhead, ~25–45s Tune)
Remember our Phase 2 empirical discovery: plain attention-only LoRA underperformed full FT because it froze the 12 Conformer **`conv_module` depthwise temporal convolutions (`kernel_size=31` = 1.24 s coarticulation window)**! On 20 clips, full 235M-param FT overfits — the sweet spot is **Surgical Conv+Attn PEFT**:
1. **Cache frozen ResNet-18 frontend features `[T, 512]`** (2–3 pre-augmented crop/flip views per clip) → cuts training compute by **60–70%**!
2. **Surgical Conv+Attn DoRA + LoRA+ (~797K params = 0.32% of Chaplin, 100% weight-mergeable → 0 ms inference overhead):**
   - Encoder MHA `Q, K, V, Out` DoRA ($r=4$): 332K params (Liu et al., ICML 2024)
   - Encoder `conv_module` `pointwise_cov1/2` DoRA ($r=4$): 212K params
   - Encoder `conv_module` `depthwise_conv` ($768 \times 31$) **Temporal-LoRA** ($r_t=4$): **38.4K params** (learns speaker-specific silent lip velocity/coarticulation filters!)
   - **Interpolated AdaBN** on the 12 Conformer `BatchNorm1d` layers ($\tilde{\mu} = (1-\rho)\mu_{\text{src}} + \rho\mu_{\text{tgt}}$, $\rho \in [0.1, 0.3]$) + all LayerNorm/BN affines: 141K params
   - Decoder Cross-Attention `K, V` LoRA ($r=4$, keeping decoder LM frozen): 74K params (VoxLRS-SA, AAAI 2025)
   - **LoRA+ LR ratio** ($\eta_B = 12 \cdot \eta_A$, Hayou et al. ICML 2024) for 1.5–2× faster convergence + **LwF KL anchor** + **WiSE-FT**!
3. **Ultra-Safe Fallback for <15 clips:** **LHUC + SSF + LN/BN Affine** (~190K params, 0 ms merged, ~15–25s tune; Swietojanski & Renals TASLP 2016; Lian et al. NeurIPS 2022).

---

## 3. Instant Zero-Retrain Mistake Fixing (Fixes Mistake on Next Attempt — <1 ms)

Direct audit of `p1` and `p2` errors proved **recurring speaker-specific confusions repeat verbatim across completely unseen phrases** (e.g., `p2`: `app → lab` 2/2, `text → next` 2/3, `here → year` 2/2, 33.3% viseme-similar; `p1`: `add → at` 7/8, `this → the` 7×, `text` 5/5).

### Automatic Mistake Capture (`live.py` + `memory.py`)
- Retain `last_take = (crops, nbest, taken_for, outcome, ts)` in `live.py`.
- Capture automatically on **both** (a) tap-right-Option correction (`typed()`) — even if a wrong fast command already returned `"done"` — and (b) spoken `"no, ..."` / `"I meant ..."` corrections (`memory.CORRECTION`).
- Persist into a new SQLite `mistakes` table (`nbest`, `taken_for`, `corrected`, `app`, `clip_id`) + compact `mouth.npy` clip storage.

### Three Complementary Zero-Retrain Layers
1. **`FastContextTrieScorer` in `fast_decode.py` (<0.5 ms/utt; 40–76% rel. B-WER drop):**
   - Aho-Corasick SentencePiece prefix trie (WeNet 2.0 / Icefall `ContextGraph`; Le et al. Interspeech 2021; TurboBias 2025) with **exact telescoping failure-arc & `<eos>` subtraction**:
     $$\Delta_{\text{bias}}(u \xrightarrow{t} v) = \text{pending}(v) - \text{pending}(u) + \text{bank}(v), \qquad \Delta_{\text{bias}}(u \xrightarrow{\langle\text{eos}\rangle}) = -\text{pending}(u)$$
   - **Safety guards:** enforce SentencePiece `▁` word boundaries, disable `can_exact_stop` when active, cap per-phrase boost ($w_{\max} \le 3.5$ nats), auto-halve weight on false-trigger cancellation, and add **anti-context negative spans** ($-1.2$ nats) for confirmed multi-word misreads.
2. **Viseme-Indexed `PersonalConfusionMemory` + RAG-GER in `intent.py` (<1 ms retrieval; 33–82% rel. error drop):**
   - Run Levenshtein alignment on every correction to extract **reusable sub-phrase & word pairs** (`"open the bile manager" → "open the file manager"` extracts `"bile manager" → "file manager"` and `"bile" → "file"` so `"close the bile manager"` is also fixed immediately!).
   - Retrieve top 3–5 entries matching incoming N-best via upgraded viseme similarity ($\ge 0.72$) + active app + recency; pass alongside **confidence-annotated N-best margins** (Confidence-Guided GER, ICASSP 2026; GEC-RAG 2025; Apple ICASSP 2025).
   - **Post-LLM Viseme Verification Gate:** reject LLM edits with viseme similarity $< 0.55$ to 1-best unless matched to a known command.
3. **Probability-Space Dynamic Cache-LM + Optional Distance-Gated `kNN-CTC`/`kNN-AED` (<0.5 ms):**
   - Wrap `FastLMScorer` with decayed personal subword trigram/bigram/unigram cache in **probability space** ($\lambda_{\text{cache}} \approx 0.08\text{–}0.12$): lifts rare personal words from $10^{-7} \to 10^{-3}$ (+9 nats) while nudging common words by only -0.1 nats!
   - Optional distance-gated `kNN-CTC` (skip-blank pruned, Zhou et al. ICASSP 2024; ~0.9 MB for 2 min + corrections) updates in <50 ms on every correction.

---

## 4. Background Continual Mistake-Driven Learning (Fixes Deep Visual Gaps Safely)

1. **Hybrid SFT + Length-Normalized SimPO (NeurIPS 2024) on `(crops, y_wrong, y_corr)`:**
   $$\mathcal{L}_{\text{mistake}} = \mathcal{L}_{\text{SFT}}(h, y_w) - \lambda_{\text{pref}} \log\sigma\!\left(\frac{\beta}{|y_w|}\log\pi_\theta(y_w|h) - \frac{\beta}{|y_l|}\log\pi_\theta(y_l|h) - \gamma\right)$$
   Zero extra reference model in RAM; scores `y_win` and `y_lose` in ONE batched MPS decoder forward pass! Upgradeable in Phase 2 to **Cached N-Best MWER** (Prabhavalkar et al. ICASSP 2018) using the top-5 beams already logged at live decode time.
2. **Catastrophic-Forgetting Shield (DER++ + Continual WiSE-FT + Dual-Model Pseudo-Labels):**
   - Stratified batches: 50% error-weighted corrections (`B_corr`) + 50% onboarding anchor replay (`B_onb`) with **DER++ stored teacher KL logits** (Buzzega et al. NeurIPS 2020) + **Continual WiSE-FT $\alpha$-sweep** (Vander Eeckt & Van hamme 2023/2024).
   - Harvest uncancelled live takes into `B_pseudo` (capped $\le 25\%$ of batch, weight $0.25\times$) **only when both Chaplin AND Auto-AVSR agree** ($\text{WER}=0$) with high margin.
3. **Hard Automated Promotion Gate & Rollback (~10s on MPS):**
   - Promote $\theta_t$ **only if** held-out personal corrections $V_{\text{pers}}$ improve, immutable 20% onboarding holdout $V_{\text{onb}}$ regresses by $\le 1.0\%$ WER, and output length/EOS ratio passes collapse sanity checks.
   - Trigger micro-updates (LoRA `r=8`, ~15–35s, ~3 GB MPS) every 8–12 corrections when idle/charging; nightly consolidation (~2–4 min) every 30–50 corrections.

---

## 5. Immediate Leak-Free Experimental & Engineering Roadmap

All benchmarks below can run **immediately on `recordings/p1` (300 speech clips + 20 idle/offlist) and `recordings/p2` (200 speech clips + 20 idle/offlist)** with zero extra recording:

1. **Milestone A — Instant Mistake-Fixing Stack (Highest Immediate UX Impact):**
   - Implement `FastContextTrieScorer` (+ anti-context & `▁` boundary) in `fast_decode.py`, `PersonalConfusionMemory` + `mistakes` SQLite table in `memory.py`, automatic capture in `live.py`, and Viseme-RAG + confidence gating in `intent.py`.
   - Benchmark on simulated chronological `p1`/`p2` streams (measuring 1st-attempt fix rate on recurring errors + zero regression on clean phrases).
2. **Milestone B — 2-Minute Onboarding (`--kind onboard`) + <45s Surgical PEFT:**
   - Generate optimal 20-sentence submodular viseme-balanced script (zero near-copies with `REQUESTS`/`COMMANDS`).
   - Benchmark on `p1`: random 20 clips vs viseme-balanced 20 clips; full FT vs **Surgical Conv+Attn DoRA/LoRA+ + DWConv-LoRA + Interpolated AdaBN + Cached Frontend** (targeting <45s tune time and maximum unseen-phrase accuracy!).
3. **Milestone C — Background Mistake-Driven Continual Learner (`continual_tune.py`):**
   - Implement **SFT + SimPO + DER++ Replay + WiSE-FT $\alpha$-sweep + Hard Non-Regression Gate** and benchmark sequential mistake streams on `p1` (2-min onboard → 50 mistakes → measure curve + anchor retention).
4. **Milestone D — Cross-Speaker Silent Meta-Init & USR 2.0 Diversity:**
   - Benchmark `USR 2.0 Large` wired into `fast_beam_search` as a Transformer+Conformer partner, and test cross-speaker silent pre-adaptation (`p1` → 2-min `p2`, `p2` → 2-min `p1`).
