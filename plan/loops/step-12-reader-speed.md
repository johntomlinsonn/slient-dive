# Loop: read the lips faster, guess better, and fix the second live session's faults

- **Plan step:** 12, after `step-12-live-fixes.md`
- **Owner:** Ahan (Claude)
- **Status:** passed; used once live, with faults left open below

## Goal

In Ahan's live session of 2026-12-22 (evening) most of the wait was reading and guessing, not planning: 1 to 3 s to read, then 0.7 to 3.8 s to guess. Shorten both without reading worse, and fix what went wrong.

## Check

- **Passes when:** the smallest beam of 5 and 10 loses at most 1 point of words right against 40 on the 150 training requests; all tests pass; `sessions dev` at least 93 of 97 and nothing unsafe. The beam rule was set after 25 of those takes had been looked at, and before all 150.
- **Not used:** the 100 test requests. **Slip:** 20 of them were read with today's models at five search settings before the rule in `step-3-train-requests.md` was seen. No new model read them, the result was dropped, and no setting was chosen by it.

## Result

| What | Before | After | How measured |
|---|---|---|---|
| Words right, free reading | 46.9% (beam 40) | 46.2% (beam 5), -0.7 (-2.9 to +1.5) | today's pair, 150 training requests, `p2` |
| Closest command and free reading | 2.36 s, slowest tenth from 3.24 | 0.99 s, from 1.25 | 15 of those takes, one at a time |
| Guess, slowest tenth | from 1.84 s | from 0.86 s | 75 of those readings, sonnet, 5 at once |
| Words right after the guess | 57.2% | 58.5% (no clear difference) | same |
| Readings of the first live session | 33 of 40 | 37 of 40 | 20 readings, twice each; the prompt was changed for them |
| Requests | 94 of 97, 2.29 s | 93 of 97, 2.07 s, 0 unsafe | `sessions dev`, 3 at once |

M5 Pro 24 GB, 2026-12-22, branch `request-test-set` with uncommitted changes, lighting of the takes not noted.

- **Changes:** beam 5 and one encoding per clip, in the live app only; six readings instead of three and "answer at once" beside the question; names of apps and of things on the screen that look alike on the lips go to the guesser; "remove it" clears a drawing without the AI; "describe", "explain" and "find when" are questions, so they end with an answer and not with a list of clicks.
- **Names from the screen** made no clear difference on the 75 takes (44.0% against 44.8%), which have no screen to go with. Whether they help live is not measured.
- **Haiku** as the guesser: 50.2% and slower. Not taken.

## Live session

Ahan, 2026-12-22, about 20:30 to 20:50, real clicks, models in use before the request tuning. Counted from the log, which stays on the Mac:

- Free reading ready 1.0 s after the key (median of 35), slowest tenth from 1.5 s. Guess 0.8 s more, slowest tenth from 1.4 s.
- 41 requests ended: 32 done (median 3.0 s), 5 cancelled, 4 failed. "Done" is what the program said, not checked by a person.
- A plan started early was used for 6 of 34 guesses.

Left open:

- **It typed into the wrong place.** Asked to start an app in VS Code, it opened a new terminal and typed the command at once, but the keyboard was still in the code file, so the command ended up in the code. It needs to check where the keyboard is after it opens a terminal.
- A new VS Code window whose picture is blank, and VS Code's Restricted Mode, stopped it.
- A long page of code takes 17 s to write.

## Next

[step-3-train-requests.md](step-3-train-requests.md) passed: models also tuned on 150 requests read 63.7% of the words of the 100 test requests, against 31.0%. The app does not use them yet; the rule for switching is in that loop. The beam of 5 was chosen with the older models, so compare it with 40 again on the new ones, not on the test requests.

## Read for this

- [lipflow, pull request 29](https://github.com/amywork777/lipflow/pull/29) (MIT; no code copied): beam 4 against 10 is 26.3% against 25.7% word errors. Also reuses keys and values and stops the search early, for 1.9x on Apple silicon with the same output, and encodes while the user still speaks. Not done here yet.
- [Phonetic retrieval](https://arxiv.org/html/2409.15353v1): giving the model names that sound alike cut errors in names. Here: names that look alike.
- [VLAA-GUI](https://arxiv.org/abs/2604.21375): most failures are agents that believe they are done. Read as a summary only.
