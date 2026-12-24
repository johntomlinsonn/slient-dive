# Round two: reading silent mouthing better

2026-12-23. [read] = page or code opened by the researcher (some long pages by keyword only). [snippet] = seen in a search result only. Nothing was installed, run or measured. Gains in "What to build" are judgements.

## Summary
1. No model below reports an open-vocabulary score on silent mouthing with a new user. LRS3 numbers are voiced TED talks.
2. Cheapest gain: show 3 choices when unsure, keep the pick as a labelled take. Our top-3 is 94% / 100% on 50 commands.
3. Next: compare the user's takes with their own confirmed takes (LipLearner: 81.7% from 1 shot, 98.8% from 5).
4. The AI's guess is run without being scored against the lips. Score it, plus on-screen names, before use.
5. FLARE (face + lips) is the one newer open reader worth a trial. Its weights card moved from CC BY-NC to MIT on 2026-12-22.
6. On lips only, out of domain, FLARE Large barely beats the Auto-AVSR we ship (36.9 vs 38.6 WER). The gain may rest on the face.
7. Voiced-to-silent costs about 5 to 9 points in small closed-set studies. Own mouthed takes close most of it.
8. Published adaptation curves (voiced) still improve up to 45 minutes; 1 minute is too little for sentences.

## Findings

### Newer readers (all scores on voiced video)
- F1 [read] FLARE paper, maker's claim: LRS3 WER 15.9 (342M, face+lips), 13.2 with a 7B LLM; WildVSR 36.9 and 34.3 with face input zeroed. Base 117M: 18.5 / 41.1. No silent test. https://arxiv.org/html/2610.19559
- F2 [read] Same table: Auto-AVSR (3448 h, 186M) is 19.1 on LRS3 and 38.6 on WildVSR. So lips-only out of domain the step to FLARE Large is 1.7 points; FLARE Base is worse. Do not expect a large gain without the face stream. https://arxiv.org/html/2610.19559
- F3 [read] FLARE licences: repo code MIT. Training data includes LRS2 and AVYT-talking, both non-commercial (LRS3 CC BY 4.0, VoxCeleb2 CC BY-SA 4.0, AVSpeech CC BY 4.0, as the paper states). https://github.com/jxzhanggg/FLARE
- F4 [read] FLARE weights card: cc-by-nc-4.0 in four commits of April 2026, mit since the README edit of 2026-12-22 (revision 4274a85). This settles round one's conflict for that revision; pin it. Data terms still apply. https://huggingface.co/Anony94/FLARE-checkpoints/commits/main
- F5 [read] Speed, maker's claim: FLARE encoder+light decoder real-time factor 0.23 on a Tesla P40; FLARE-LLM 1.31 to 1.42, so the LLM form is not for us. https://arxiv.org/html/2610.19559
- F6 [read] FLARE on a Mac: Silent Dictation (code Apache-2.0) has a plain PyTorch port without fairseq; claims 0.2 s a sentence on M5 Max, 4.8 GB download turned into 0.8 GB. Reuse candidate. https://github.com/KeWang0622/silent-dictation
- F7 [read] Same project, maker's claim, 120 voiced VidTIMIT sentences: its older reader 47.5 WER, FLARE lips 36.8, lips+face 32.7, +LLM rescoring 30.7. Its "Auto-AVSR 19.1" may be the Chaplin checkpoint, not our helper. https://raw.githubusercontent.com/KeWang0622/silent-dictation/main/docs/RESEARCH.md
- F8 [read] Speechless (MIT app) ships FLARE Large in a signed Mac app and converts to FP16; a second proof it runs on Apple silicon. https://github.com/andytyler/speechless
- F9 [read] USR 2.0: repo MIT; README lists VSR WER down to 17.6 (Huge, LRS2+LRS3+Vox2+AVSpeech). Weights on Google Drive; no weights licence seen. https://github.com/ahaliassos/usr2
- F10 [read] VALLR: 18.7 LRS3 (maker's claim), weights on Google Drive, licence CC BY-NC 4.0. Not usable beyond research, and no gain over our helper worth the work. https://github.com/MarshallT-99/VALLR
- F11 [read] WildVSR study: published readers lose about 30 WER points on a fresh set built the LRS3 way. LRS3 numbers overstate real use. https://arxiv.org/html/2311.14063
- F12 [read] Our two weight sources: the repo Chaplin's weights come from says non-commercial use only (Chaplin's own code is MIT; corrected by the lead session); Auto-AVSR code is Apache 2.0 and says weights may carry their datasets' terms. https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages

### Voiced against silent, and personal data
- F13 [read] Petridis 2018, 53 people, digits and 10 phrases, speaker-independent: trained on normal speech, accuracy drops 8.3 points (digits) and 8.5 (phrases) on silent. Silent stays lowest even when trained on silent. https://arxiv.org/abs/1802.06399
- F14 [read] Kashiwagi 2023 (AV Digits and similar, 10 phrases): viseme error 5.87 normal vs 12.49 silent when trained on normal only; adding silent data 7.48; a viseme distance loss 7.07. Their loss with 400 silent clips matched the plain baseline with 800. Small closed set. https://arxiv.org/pdf/2305.14203
- F15 [read] LipLearner: one-shot model registered by voice scored 87.29% on voiced repeats and 81.67% on silent ones, a 6 point drop. So voiced takes are usable enrolment, mouthed better. https://arxiv.org/html/2302.05907
- F16 [read] LipLearner user study: 30 commands (20 user-made), 81.7% with 1 take each, 96.5% with 3, 98.8% with 5; a small classifier over a contrastive encoder, updated on the phone. Code and weights MIT, pretrained on LRW. https://github.com/rkmtlab/LipLearner
- F17 [read] Personalized Lip Reading (AAAI 2025), 20 speakers, voiced, baseline 47.3 WER: 1 min 46.2 (some speakers worse), 5 min 43.4 (19 of 20 better), 15 min 42.5, 30 min 41.4, 45 min 40.9, still improving. Full fine-tune of front and back reached 40.0; LoRA 0.7M weights 41.5. https://arxiv.org/html/2409.00986
- F18 [read] Korean personalisation (2026, voiced, character errors): an adapter gains 2.13 points at 7 minutes and 3.58 at 29 minutes over 12 speakers. More than half the gain comes early. https://arxiv.org/html/2609.28988
- F19 [read] EMG, for comparison only: training on silent recordings cut word error from 64% to 4% in one condition and 88% to 68% in another, against vocalised-only training. https://arxiv.org/html/2010.02960
- F20 [read] EMG wearable, 8 commands, 4 people: under 10 minutes of new data recovers more than 10 points after a new session. Sessions differ; recalibration matters. https://arxiv.org/html/2603.02847
- F21 [snippet] Synthetic lip video helps readers trained at scale (SynthVSR 2023). Nothing found for personal or silent mouthing synthesis. Not worth a day for us. https://arxiv.org/pdf/2303.17200
- F22 [read] Lipflow learns from corrections: rereads the pasted field for 30 s, diffs the user's edit, saves mouth clip plus corrected text. Its face training updates only the visual front end from 24 practice sentences and keeps it only if held-out clips improve. https://raw.githubusercontent.com/amywork777/lipflow/main/lipflow/corrections.py
- F23 [read] Silent Dictation calibration: about 5 minutes, bad takes (short, still lips, lost face) refused at once, every fifth sentence held out, new model kept only if it wins; History corrections become training data. https://raw.githubusercontent.com/KeWang0622/silent-dictation/main/silentdict/train.py

### Names on the screen
- F24 [read] Audio ASR, GPU biasing: entity word error 60.5% to 52.4% on Earnings21 with the right list (oracle list, so an upper bound). No lip-reading figure found. https://arxiv.org/html/2306.15685
- F25 [snippet] Adaptive transducer biasing: errors rise once the list passes about 100 entries. Keep a screen list short. https://arxiv.org/pdf/2306.00804
- F26 [read] Lipflow's smallest version: names from window title and text near the cursor plus a user word file; a stable re-sort of the n-best by how many of them a guess holds. No measured gain given. https://raw.githubusercontent.com/amywork777/lipflow/main/lipflow/vocab.py
- F27 [read] Silent Dictation: LLM (Qwen3-4B) may only rescore the reader's 10 best, never write; 32.7 to 30.7 WER. With a phrase list, forced scoring picked 87.8% of sentences from 84 phrases. https://github.com/KeWang0622/silent-dictation/blob/main/docs/RESEARCH.md
- F28 [snippet] "Not Only Vision" (ICCV 2025) feeds topic or description text into an LLM lip reader to help rare words; the PDF refused our fetch, no numbers. https://openaccess.thecvf.com/content/ICCV2025/papers/Yuan_Not_Only_Vision_Evolve_Visual_Speech_Recognition_via_Peripheral_Information_ICCV_2025_paper.pdf

### Unsure answers, products, users
- F29 [read] SRAVI, 16 laryngectomy patients, 652 tries, fixed phrases, 3 candidates shown and the user picks: right on first attempt 43%, within three attempts 67% (attempts are new videos, as the table defines them). Far under the maker's earlier 74 to 86%. https://pmc.ncbi.nlm.nih.gov/articles/PMC12860178/
- F30 [read] Speechless author: works best saying it normally but inaudibly; exaggerating made it worse. One person, anecdote. Silent Dictation instead says to mouth clearly. Testable with our takes. https://speechless.ajt.dev/blog/
- F31 [read] Silent Dictation's stated limits: front light matters most; beards, masks, side light, head turn reduce accuracy. Maker's advice, not a measurement. https://github.com/KeWang0622/silent-dictation#readme
- F32 [read] FLARE paper: lips-only error rises with head yaw on LRS2 and LRS3; with the face added no significant link. A possible help for off-centre webcams. https://arxiv.org/html/2610.19559
- F33 [read] Lip-Interact (UIST 2018): 44 phone commands by silent speech with the front camera; abstract only, accuracy not opened. https://api.openalex.org/works/doi:10.1145/3242587.3242599
- F34 [read] Hacker News on a silent-speech glasses launch: commenters insist on local processing and name disabled users as the case. No first-hand lip-app experience there. https://news.ycombinator.com/item?id=50340401

## What to build
Ordered by expected gain per day (judgement). Set pass limits before each run; never train or enrol on a tested take.

1. **Three choices when unsure, pick with a key; the pick labels the take.** When `sure` is false, show the top 3 commands plus the AI guess; 1/2/3 runs it, Esc drops. With `--save-takes`, store the pick as the take's proposed label (keep the yes-to-save rule; risky actions still ask). Files: `live.py`, `panel.py`, `panel.swift`, `clip.py`. Works if: replay of held-out takes gives right-in-3 far above right-first (the step 3 loop records top-3 of 94% for p1 and 100% for p2 on 50 commands, with right-first about 90% at best; measure on the 530 list too). Effort 1 to 2 days.
2. **Own-take matching.** Keep the encoder features of confirmed takes; score a new take by nearest neighbour (cosine, or DTW over frames) and add it to the ranking score. No training, grows with use (F16). Files: `rank.py`, `pair.py`, `live.py`. Works if: on p2, enrol one sitting, test the other (split by sitting), right-first rises by a set amount over `rank_together` alone. Note the current tuned models were trained on those phrases, so use models that held them out. Effort 1 to 2 days.
3. **Lips judge every candidate, screen names included.** Before running a guess, pool: top commands, free n-best, AI guesses, and at most 20 phrases from visible names ("open X", "click X"); score all with `pair.judge` and a small penalty for screen-only phrases. Today `resolve` returns the AI's first guess unscored, and screen names reach only the AI as text. Screen text is untrusted: a screen phrase never counts as "sure" and risky checks stay. Files: `intent.py`, `live.py`, `pair.py`. Works if: held-out takes with a fixed distractor screen list gain on names and lose nothing on commands. Effort about 1 day.
4. **Agreement as confidence.** Feed "Auto-AVSR's first equals Chaplin's" and flip agreement into the not-sure rule; step 4 named this as the next lever. Files: `not_sure.py`, later `rank.py`/`web.py`. Works if: step 4's limits (reuse of the same readings is not blind; say so). Effort half a day.
5. **FLARE trial, offline only.** Port from Silent Dictation, pinned revision, run untuned lips-only and face+lips on held-out mouthed commands and requests (needs a face crop from the saved videos), then tune the winner. Compare with the tuned pair. Works if: a preset gain for both people, not only p2. Stop after day one if untuned face+lips is not well above untuned Auto-AVSR. Effort 2 to 4 days.
6. **Calibration that refuses bad takes and says how to mouth.** Reject short, still or face-lost takes at once; record one short set "natural but silent" against "exaggerated" and keep the better style (F30). Files: `record.py`. Works if: same phrases, both styles, held-out words right differ clearly. Effort 1 day plus a person recording.
7. **Leave alone:** synthetic mouthing, LoRA (lost to full tuning in our loop), LLM decoder readers, VALLR, more free-form LLM repair.

## Gaps
- No study found of open-vocabulary lip reading on silent mouthing with modern readers; no FLARE, USR 2.0 or VALLR silent result.
- Zero-AVSR: the repo name tried (ms-dot-k/Zero-AVSR) does not exist; not opened. MultiVSR: code repo shows no licence. Other 2026 readers may exist that two searches missed.
- SilentSpeller paper not opened (snippet: 97% characters offline, a tongue sensor, not lips). Lip-Interact's accuracy and data amounts not opened.
- No measured gain of on-screen biasing for lip reading.
- Users with speech or motor impairment: only the SRAVI study. Nothing measured on beards, glasses, fatigue. Reddit not tried.
- FLARE face+lips on a Mac was not run here; the speed and accuracy claims are makers' own.
- Whether AV Digits is still unreachable was not rechecked (our note of 2026-12-21 says offline).
