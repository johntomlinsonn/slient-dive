# Silent speech and misread-prone input: interface findings (2026-12-22)

Labels: [M] measured in a study, [D] documented by the maker/authors/guideline, [I] my inference. Some pages were read through a summarising fetch tool; re-check numbers before quoting them outside.

## 1. "I can see you": framing, distance, light
- LipLearner (CHI 2023): phone app crops the lips; the paper (first 100k of 122k characters read) describes no framing guidance. One participant found the live camera view distracting. [M] https://arxiv.org/html/2302.05907v1
- MELDER (CHI 2024): a red blinking dot when lips are detected, grey and still when they are not. [D] https://lpandey21.github.io/CHI2024_MELDER.pdf
- Pandey et al. (CHI 2021), 12 people, Wizard-of-Oz: live video was rated more informative about lip detection; a grey dot turning red was rated less intrusive and more private. No reliable difference in preference, effectiveness, perceived speed or accuracy. [M] https://www.asarif.com/pub/Pandey_CHI2021_Silent_Speech_Acceptability.pdf
- iPhone Eye Tracking: phone steady about 45 cm from the face, face well lit, optional "Face Guidance"; recalibrates itself if the face or phone moves enough. [D] https://support.apple.com/guide/iphone/control-iphone-with-the-movement-of-your-eyes-iph66057d0f6/ios
- Face ID: 25 to 50 cm. [D] https://support.apple.com/102381
- macOS Edge Light (26.2+, Apple silicon) lights the face from the screen; 2024+ Macs can turn it on automatically in dim rooms. [D, via search summary] https://support.apple.com/en-md/guide/mac-help/mchl06927be8 and https://www.macrumors.com/how-to/use-edge-light-feature-facetime-macos/
- Google Meet detects underexposure and offers to brighten. [D, search summary] https://support.google.com/meet/answer/9302964

## 2. When unsure: act, choose, or repeat
- Apple HIG (ML): show results directly when confidence is high, ask when low; keep options few, ranked, distinct; no raw percentages; check confidence tracks quality first. [D] https://developer.apple.com/design/human-interface-guidelines/machine-learning
- Google: explicit confirmation only for hard-to-undo actions or costly mistakes; otherwise say what was understood and carry on. [D] https://developers.google.com/assistant/conversation-design/confirmations
- Google, no match: short reprompt, then examples or a best guess, give up after the second or third; never repeat the same wording. [D] https://developers.google.com/assistant/conversation-design/errors
- Larson and Mowatt 2003 (spoken dictation, not silent). Study 1, 12 people, correcting a 90-word paragraph: keyboard 314 s, choice list 403 s, re-speak 411 s, voice commands 1029 s. Re-speak fixed the word 68% of the time, the list 38%; the list was still liked most (5.3 vs 5.1 of 7). Study 2, 6 people, free choice: re-speak liked far more (6.7) than the list (4.5); the list held the right word under 40% of the time; "list, then re-speak without closing it" was the common two-step repair. [M] https://www.microsoft.com/en-us/research/uploads/prod/2021/06/Larson-Mowatt-2003-speech-error-correction-the-story-of-the-alternates-list.pdf
- [I] Choices pay off only if the right answer is usually among them. Measure top-3 hit rate before building a picker. No study found comparing act / choose / repeat for lip reading.

## 3. Correction and learning from it
- LipLearner: on a wrong result the user picks the right label, the sample is added and the classifier retrains on the phone in about 2 s. 16 people, 30 commands: 81.7% right with 1 example, 96.0% with 3, 98.8% with 5; usability score (SUS) 84.8. Reported false wake-ups become negative samples. [M] https://arxiv.org/html/2302.05907v1
- Larson and Mowatt: hold-to-talk, separate command/dictation buttons and a cheap list raised list use from 8% to 47% (across studies) and stopped errors piling up. [M] (URL above)
- Apple HIG: choosing from suggestions is less work than free correction; show the fix at once, save it, allow correcting a correction. [D]
- Chaplin: Option toggles recording, a local LLM rewrites the raw reading and types it at the cursor; the README shows no correction step or status display. [D] https://github.com/amanvirparhar/chaplin

## 4. Teaching what to say and how to mouth it
- LipLearner: user says a command aloud once; phone speech recognition writes the label, lips are stored (editable, or typed). Users make their own commands and wake phrase. [D] https://arxiv.org/html/2302.05907v1
- Meta neural handwriting tips: print, wrist rested, do not wait for each letter; typos are fixed as you go. [D, search summary] https://www.meta.com/help/ai-glasses/866944989643926/
- Pandey 2021: participants mouthed much more slowly than they spoke, expecting better accuracy (it could not matter in a Wizard-of-Oz), and this lowered their ratings. [M] So say what pace to use. [I]
- SottoVoce: users can adjust mouth movement to improve recognition. [D, abstract via search] https://arxiv.org/abs/2303.01758
- Apple HIG, calibration: short, say why, show progress, help if stuck, skippable, redoable. [D]
- Exaggerated mouthing: no study found showing it helps machine lip reading. Do not advise it without testing. [I]

## 5. Speed, feedback text, privacy signals
- MELDER, 12 people: grey words turning black once confident. Phrase-at-once version got higher willingness-to-use than word-by-word, and most (8 of 12) called it fast although the model was the same. Actual 5.6 wpm vs Google Assistant's 30.5; users rated it more private. [M] https://lpandey21.github.io/CHI2024_MELDER.pdf
- Pandey 2021: users tolerated more errors in silent than spoken input, for privacy; willingness was highest at 0 to 5% errors and lowest at 20%. [M]
- Same study: some feared always-on lip tracking when video was shown. [M]
- AlterEgo: answers by bone-conduction audio; reported about 90% accurate with per-user tuning. No correction UI found. [D, press] https://www.media.mit.edu/projects/alterego/overview/ and https://tech.yahoo.com/wearables/articles/world-first-telepathy-device-lets-165803590.html
- Meta band: a haptic tick confirms a gesture registered. [D] https://www.meta.com/emerging-tech/emg-wearable-technology/
- Mac camera light comes on whenever the camera does. [D] https://support.apple.com/102177 [I] It does not say whether lips are being read right now.

## Not found
AlterEgo or SilentWhisper correction screens; Google or Apple silent-speech product UI; Center Stage or video-call "move closer" wording; official Face ID prompt wording; Vision Pro framing coaching (only: look at dots and pinch, https://support.apple.com/en-gb/118503); an NN/g study of n-best or confidence display; any act/choose/repeat comparison for silent speech.

## Ideas worth copying (all [I], untested here)
1. While right Option is held, a small dot in the box: steady grey = no lips, red = lips seen; words not video.
2. Only when detection fails, show a thumbnail with one fix: "move closer", "more light", "centre your mouth".
3. Confident and undoable: act at once, show what was understood, keep Undo one key away.
4. Unsure: up to 3 numbered choices, press 1 to 3; holding Option and mouthing again replaces them.
5. Ask first only for send, delete, pay and other hard-to-undo acts, whatever the confidence.
6. Each pick or typed fix is saved as an example of that phrase for that user (ask once; keep on the Mac).
7. After two misses, stop repeating: offer typing and show three phrases that work well here.
8. First run: mouth about 5 favourite commands a few times each, with progress, "normal pace", and skippable.
