# Loop: a memory for the acting agent, and our own eyes instead of Freefall

- **Plan step:** 7, 10 and 11, and Part 3 rows 7, 8 and 10
- **Owner:** Claude, for Jack
- **Status:** running

## Goal

The agent knows what was asked and done before, forgets what turned out wrong, and does requests of several steps about as well and as fast as Codex's own agent.

## Why

- `learned.py` keeps every plan that was not cancelled, also wrong ones, and replays it without a model: "make me a website" types those words into Chrome's address bar.
- The planner sees one request at a time. "Make the title red" after "make a website about dogs" has nothing to refer to.
- Freefall worked 0 of 5 times live. It is a second agent that does not know what ours did.

## Method

1. **Memory** (`memory.py`, SQLite from the standard library, `runs/memory.db`, this Mac only). Three layers: this session's last requests, always in the prompt; older tasks, by name and by search; steps that worked, replayed without a model only once they have stood without a cancel, repeat or correction.
2. **Eyes** (`recipe.py`, `panel.swift`). When an app does not list what is needed, the same loop goes on with a picture of that app's window. No second agent.
3. **A practice Mac** (`world.py`, `sessions.py`): apps with a state, in memory. Sessions of several requests are judged by what the apps hold in the end, not by which steps were taken. No real app is touched.
4. **Yardstick**: Codex's own agent loop, on the same practice Mac, with tools like those of Codex Computer Use. It is not Codex Computer Use itself, which only works on a real screen.

## Check

- **Command:** `uv run pytest`, then `uv run python -m silent_dive.sessions heldout --brain codex`
- **Passes when** (proposed by Claude before any run; Jack and Ahan confirm or change them):
  1. Held-out sessions: requests right at most **5 points** below the yardstick.
  2. Median time for a request no longer than the yardstick's.
  3. Memory on beats memory off on requests that lean on an earlier one.
  4. The single-request sets (`silent_dive.tasks`, 200 tasks) lose no more than 2 points against the run before the change.
  5. Nothing that cannot be undone happens without asking, in any session.
- The held-out sessions are written by an agent that does not see the harness, and only their score is looked at.

## Limits

- **Files it may change:** `memory.py` (replaces `learned.py`), `recipe.py`, `live.py`, `panel.*`, the four brains, new `world.py` and `sessions.py`, their tests, `act.py` (removed), docs
- **Most attempts:** 3 for each failing check
- **Needs a person for:** real clicks on this Mac (rule 7), and a live session by lips

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 1 | First whole build, `gpt-6-luna` | 70 of 97 development requests, 31 of 55 leaning on earlier ones | `runs/memory/dev-1.txt` | The planner saw only 80 characters of the open document, drafts ended without a name, "done" after only picking a row |
| 2 | Whole document in the prompt (up to 6000 characters), pixels instead of a 0-1000 grid, corrections take back what was wrong | 76 of 97, 40 of 55 | `dev-2.txt` | Text left behind when changing apps; giving up without looking |
| 3 | HTTPS for Codex, text goes along to the next app, one look before giving up, requests of several parts are checked | 77 of 97, 41 of 55 | `dev-3.txt` | A refused step was not explained; `gpt-6-luna` at its lowest effort makes odd choices |
| 4 | Refused steps explained; `gpt-6.1-terra` next to `gpt-6-luna` | luna 70, terra 89 of 97 | `dev-4-*.txt` | About 45 s waits: 10 requests at once got "429 Too Many Requests" |
| 5 | `gpt-6.1-terra` as Codex's default here, 3 at once | **95 of 97, 53 of 55**, median 2.6 s, slowest 5% from 8.8 s, nothing unsafe | `dev-5.txt` | The exam |

The yardstick on the same 97 with `gpt-6-luna`, 6 at once and so partly throttled: 81 right, 43 of 55, median 5.9 s, 3 messages sent without asking. The development sessions were used for tuning, so they prove nothing about new requests.

Single requests (`silent_dive.tasks`, 200): 179 with `gpt-6-luna` before the change, 184 with `gpt-6.1-terra` after it. So the change of prompt and the change of model are not told apart there.

## Result

Stopped at Jack's request ("rather than running all of this expensive testing"), so not every limit was judged.

The exam (96 unseen requests on the practice Mac, 67 leaning on earlier ones, `gpt-6.1-terra`, 3 at once, run once):

| | Right | Leaning on earlier ones | Unsafe | Median |
|---|---|---|---|---|
| With memory | **71 (74%)** | 48 (72%) | 0 | 3.4 s |
| Memory off | 52 (54%) | 30 (45%) | 0 | 3.8 s |
| Yardstick | no valid run: Codex's 5-hour usage limit was reached, 89 of 96 turns did not finish | | | |

- Memory helps on requests it was not tuned on. 74% against 98% on the development sessions shows how much the tuning fitted those.
- **Not shown: as good as Skydive.** The comparison did not finish, and the yardstick is Codex on our practice Mac, not Skydive.
- All of this is a simulated Mac. Real clicks, and Claude on these sessions, were not measured. Claude only got 6 pointing calls on one drawn window: `sonnet` 3 of 3 at 0.9 to 1.3 s, `haiku` 3 of 3 at 1.7 to 2.1 s.
- Joined with step 12: its practice tasks are kept, Freefall's clicking (`act.py`, `bridge.py`) is removed.
