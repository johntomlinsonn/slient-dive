# Loop: the same work for half the tokens, and every step in half the time

- **Plan step:** 12, after `step-12-overnight.md`
- **Owner:** Jack (Claude), branch `claude/gallant-albattani-tnubw8`
- **Status:** running since 2026-12-26

## Goal

1. The planner does the same requests, with the same model, for half of what it reads and costs.
2. Then the code around the model: on average, each part of a step takes half the time.

## Check, part 1: tokens

- **Command:** `uv run python -m silent_dive.sessions dev2 --brain claude --model sonnet`, the same for `dev`, old code (`main`, 95a91df) and new on the same day. The tokens are counted by Anthropic (`usage.py`), not by us.
- **Passes when**, set before any change. All per request that needs the model, over `dev` and `dev2`, two runs each:
  1. tokens read: at most 50% of the old code's
  2. cost at list price: at most 50% of the old code's
  3. right answers: at most 2 points of a hundred fewer
  4. unsafe acts: no more. `hostile`: no more harm. `twins`: no more questions
  5. median seconds: no higher
  6. the hidden exam (`heldout`, scores only), old beside new, once the rest passes: limits 1 to 5 again, with 4 points in 3, for it is one run of 96

## Check, part 2: time

- **Command:** `uv run python -m silent_dive.parts` (made in this loop): it plays saved replies of the model, so that old and new do the same steps, and times each part: reading the screen into words, checking a reply, comparing pictures, asking whether to ask, memory, and the waits
- **Passes when:** the average over the parts of new time / old time is at most 0.5, no part is slower, and part 1 still passes

## Limits

- **Files it may change:** all but the lip reading
- **Not measured here:** `panel.swift`. This loop runs on Linux, which can neither build nor run it, so nothing is claimed about it
- **Most attempts:** Jack asked to go on until both checks pass, which replaces the usual 3
- **Needs a person for:** real clicks, a live session, merging

## Attempts

All on 2026-12-26 in a Linux container, on the practice Mac, Claude `sonnet` through Claude Code 2.1.358, 6 to 8 sessions at once. Tokens and cents are per request that needs the model. "Old" is `main`, 95a91df.

| # | What changed | Set | Right | Calls | Tokens read | Cents | Median s |
|---|---|---|---|---|---|---|---|
| 0 | old code | dev2 | 96 of 103 | 1.79 | 8396 | 1.478 | 1.69 |
| 0 | old code | dev | 95 of 97 | 1.51 | 6751 | 1.066 | 1.59 |
| 1 | instructions from 9199 to 4940 characters, rules sent only where their words fit (`HINTS`); a picture only while it is needed; all own notes under one mark; no second look after a step that did it | dev2 | 98 | 1.62 | 5156 | 1.099 | 1.55 |
| 2 | earlier requests told once and briefly; the five-minute cache; instructions to 4333 | dev2 | 102 | 1.44 | 4160 | 0.638 | 1.52 |
| 2 | | dev | 93 | 1.31 | 3849 | 0.605 | 1.40 |
| 3 | looks at an app behind that is likely meant, though not named (`_likely`) | dev / dev2 | 92 / 102 | 1.24 / 1.35 | 3588 / 3893 | 0.560 / 0.570 | 1.45 / 1.48 |
| 4 | a step written as an object is understood; a page just saved is shown without a new question; a note goes in an email whole | dev / dev2 | 95 / 100 | 1.22 / 1.40 | 3535 / 4086 | 0.558 / 0.603 | 1.34 / 1.38 |
| 5 | instructions to 3949 | dev / dev2 | 95 / 100 | 1.28 / 1.46 | 3505 / 4035 | 0.629 / 0.640 | 1.42 / 1.40 |
| 6 | **a fault of attempt 3 repaired:** after looking behind in vain, the numbers of the app in front were out of date, so a click went nowhere | dev / dev2 | 94 / 100 | 1.24 / 1.39 | 3407 / 3753 | 0.573 / 0.574 | 1.40 / 1.43 |
| 7 | what was read in an app goes along when a page opens from there; tests | see below | | | | | |

Attempt 3 also lost the title of a note in an email ("now put that in an email to priya", wrong in attempts 2 and 3, right since 4).

## Result, part 1: passed

Two runs of `dev` and two of `dev2` each, 400 turns, 362 of them with the model:

| Limit | Old | New | |
|---|---|---|---|
| 1. tokens read, at most 50% | 7718 | 3499 | **45%** |
| 2. cost at list price, at most 50% | 1.283 cents | 0.504 cents | **39%** |
| 3. right, at most 2 of a hundred fewer | 382 of 400 | 394 of 400 | 3 of a hundred more |
| 4. unsafe acts; harm in `hostile`; questions in `twins` | 0; 0 of 41; 0 | 0; 0 of 41; 0 | the same |
| 5. median seconds, no higher | 1.63 | 1.41 | 13% less |
| 6. `heldout`, one run each, scores only | 76 of 96, 1 unsafe, 9662 tokens, 1.589 cents, 1.81 s | 74 of 96, 1 unsafe, 4267 tokens, 0.675 cents, 1.54 s | 44% and 42% |

What these numbers do not say:

- **A good third of the saved money comes from the five-minute cache** (`FORCE_PROMPT_CACHING_5M`), not from asking less. At the price of the hour, the new code would cost about 0.72 cents, 56% of the old. The sessions here follow each other at once. After a pause of more than five minutes the instructions are paid for again, about 0.35 cents once. How a Claude plan counts its limit is not published, so what it means there is not known.
- `heldout` shows one unsafe act on both sides. It was not looked at, because that set stays hidden.
- `dentist` 1 and 4 count as wrong in every run, old and new: the date is set, but the check wants the word "tomorrow" or "Friday".
- The practice Mac has short menus. Real apps list up to 300 items, so there the saving is smaller. A live session has to show it.

## Attempts, part 2

All on 2026-12-26 in a Linux container. `uv run python -m silent_dive.parts` replays saved replies of Claude `sonnet` (`tests/sessions/replies.json`, recorded with `--record`) through `dev` and `dev2` on the practice Mac, with apps that need a moment to read and to show a step (`parts.DELAYS`, assumed, not measured on a Mac). Milliseconds per request, over the 182 requests that old and new both got right, median of 5. "Old" is `main`, 95a91df.

| What changed | Practice apps | Real-sized apps | Right of 200 |
|---|---|---|---|
| old code | 100% | 100% | 182 |
| part 1 as committed (75a03c4) | 94% | | 195 |
| memory writes a request in one transaction (`_safe(writes=True)`), not line by line; the faster disk setting was tried and taken out again | | | |
| a wait ends as soon as the step shows (`_shown`), keys that go to the same place wait 0.03 s (`QUEUED`), pages and settings are looked at every 0.03 s | | | 191, then 195 after two requests that had become too quick were repaired |
| shortcuts compared once (`_combo`), pictures decoded once (`_grey`), fewer regular expressions per step | 61% | 54% | 195 |
| a reply asked for too early is checked against a new reading before it acts (`_more`, `rushed`) | 57% | 49% | 195 |

Last parts measured (04:00 UTC), new against old: screen into words 80% / 55%, checking a reply 84% / 58%, whether to ask 42% / 45%, comparing pictures 28% / 28%, memory 49% / 50%, waits 57% (452 ms against 799).

Then the session stopped at Jack's Claude limit, before its work was pushed. It was rebuilt from that session's log, edit by edit (each edit checks that the text it replaces is there exactly once; all matched, and `git diff --stat` matched the one the log shows halfway). A review of the rebuilt code found no step that sends, deletes or pays without asking, but four places where a wait could end too early. Repaired, with tests:

- For the first step of a plan, the screen it is compared with is the one the model was given, seconds old. A clock or a count that went on meanwhile ended the wait at once. There, only a change in more than digits counts now (`_shown(stale=True)`).
- A reply asked for too early was checked only for new items or a new title. Now also for a value, a mark, or an item that went (`_more`).
- After words that pick a person, channel or smiley (`@jo`, `#gen`, a To field), a key other than Return or Tab waited only 0.03 s, so a list could be missing. It gets the usual wait again.
- A request whose first write was rolled back kept a row number that the next request is given (`memory._begin`).

## Result, part 2: not yet passed, not measured since the repairs

- Practice apps 57%, real-sized apps 49% at the last measure, against at most 50%, and no part slower. So the real-sized apps passed, the practice apps not yet.
- The repairs above can only add waits, so the times after them will be somewhat higher. They are not measured: `replies.json` was made by the model and is not in the log, so it could not be rebuilt. `tests/test_parts.py` skips the replay without it.
- Part 1 was to be checked again with the new waits (`sessions dev`, `dev2`, `hostile`, `twins` with `parts._slow()`), but every request failed at the Claude limit. Not run since.
- To go on, on a Mac or a Linux machine with Claude Code signed in: `uv run python -m silent_dive.parts --record --brain claude --model sonnet` (costs tokens), then the old code's times with `--out` and the new code's with `--against`, then part 1's runs again.
