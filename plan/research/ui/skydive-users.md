# Skydive: what independent users and press say about using it (read 2026-12-22)

Pages were read through a summarising fetch tool, so details are paraphrase of paraphrase. HO = hands-on, 2H = second-hand. Counts are rough, over about 20 pages read, many of them blogs.

## 1. Delightful or intuitive
- **Speed** (most common praise, about 10 sources): acts before you finish speaking; change course mid-task. HO https://www.androidauthority.com/chatgpt-skydive-hands-on-how-to-use-3748612/ ; one creator tally puts it at 30 of 32 videos (2H) https://damex.digital/blog/openai-skydive-review/
- **Draws on your screen**: circles and arrows showing where to click, a tutorial feel; drawings persist across apps until dismissed (15 of 32 creators mention annotations). HO https://www.xda-developers.com/tried-openais-skydive-everything-i-thought-chatgpt-would-be-four-years-ago/ ; https://karozieminski.substack.com/p/openai-skydive-for-mac-review
- **A "Control computer" bar floats above the app**; a panel shows the instruction being followed. HO XDA, Android Authority.
- **Take over by moving the mouse; Esc twice stops**; mic waveform click stops listening; an on-screen stop button; same shortcut (Control+Space) exits. 2H https://www.scaler.com/topics/open-ai-skydive-explained/
- **Asks a clarifying question** (who is the email for), confirms before sending or deleting. HO XDA.
- **Vague references work** (found a file without name or path). HO XDA.
- **Quiet**: a Verge reviewer liked that it works silently (2H via Karo Z); others want speech (see 3).

## 2. Confusing, annoying, scary
- **Cost/limits, listening is billed** (most common; about 10 sources; 22 of 32 creators). Idle listening drains the allowance. https://aisecret.us/your-silence-is-on-the-meter/ (2H); XDA used half a week in testing (HO).
- **Privacy/trust, live screen and mic** (about 7; 19 of 32). Hacker News comparisons to Recall (opinions) https://news.ycombinator.com/item?id=50948156 ; setup permission requests made a WIRED reviewer uneasy (2H) https://superpowerdaily.com/posts/wired-gets-skydive-to-edit-video-and-haggle-through-a-mirrored-iphone
- **Not seeing what it did** (about 4): WIRED: a Bluetooth prompt vanished before he saw what Skydive chose; he had to take its word (same URL, 2H). XDA: so fast that a misunderstanding shows only when partly done; no easy pause-and-review (HO).
- **Wrong or overeager action** (about 5): published an edited article unreviewed (ZDNET, 2H via aisecret/Karo Z); acted mid-sentence and clicked an Update button that had replaced Status (1 HO poster) https://community.openai.com/t/skydive-feels-magical-but-it-still-has-problems/1442215 ; opened an old app via Spotlight, deleted active audio (2H, damex).
- **Listening state / accidental triggers** (about 4): kept listening when the streamer wanted it to stop (HO) https://limitededitionjonathan.substack.com/p/skydive-openai-has-solved-ai-for ; a third-party wake-word tool warns noise and other speakers can trigger it https://github.com/occcat/hi-skydive (not a Skydive report). Search summaries also mentioned a user whose background music burned the plan; I did not open that source, so unverified.
- **Takes the shared cursor and keyboard**, you supervise instead of work (2 to 3): 2H/opinion https://axali.substack.com/p/a-misfire-by-openai
- **Voice is awkward or disruptive in shared rooms; passwords aloud** (several HN commenters, plus New Atlas) https://news.ycombinator.com/item?id=50895017 ; https://newatlas.com/ai-humanoids/openai-skydive-computer-control (2H). Only about the first quarter of the 429k-character HN thread was read.

## 3. Asked for
- **Push-to-talk** instead of always-on (a streamer's guest, HO-context, Limited Edition Jonathan; open-source projects add it, e.g. https://github.com/Valen-Team/open-skydive/pull/158). His host preferred always-on, so not unanimous.
- **Look-to-talk** with a visible listening indicator and adjustable delay (1 forum poster) https://community.openai.com/t/feature-request-look-to-talk-context-aware-listening-in-skydive/1446156
- **Spoken replies when asked by voice, own desktop to work in, glanceable progress** (axali).
- **Pause and review mid-task; clear drawings easily; cost visibility** (XDA, HO).
- **Silent/whisper input**: about 11 HN commenters discuss mouthing, whispering or wearables; one says accuracy must improve first. Thread 50895017.
- **Wait until I finish before acting** (1, forum). Remember my saved instructions (1, Karo Z).

## 4. Applies to a hold-a-key, mouth-silently, notch-box app
Holding a key removes the listening ambiguity, idle cost and background triggers. Silent mouthing removes the shared-room objection. The new risk is misreading, so the box must show what was understood before anything irreversible.

## Not found
- No usable Reddit, X, Bluesky or Threads posts; no YouTube watched directly.
- TechRadar and Tom's Guide bodies did not load; R&D World returned 403.
- No independent designer teardown of sounds, motion or cursor styling (GitHub reconstructions only). No user description of any sounds.

## Lessons
1. Show the understood request in the box as words, before acting; let one tap cancel or fix it.
2. Make state unmistakable: reading (key down), thinking, doing, done; nothing captured when the key is up, and say so.
3. After each action, leave a short trace of what was clicked, including things that vanished.
4. Stop must be instant and obvious: Esc, key press, or mouse movement.
5. Confirm only irreversible steps (send, publish, delete); never guess on low confidence, offer 2 to 3 choices.
6. Point on screen (highlight the target) and clear the mark by itself.
