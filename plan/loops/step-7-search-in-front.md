# Loop: search in what is in front

- **Plan step:** 7 (use context)
- **Owner:** Ahan (Claude)
- **Status:** passed with tests, 2026-12-30; not yet tried in a live session

## Goal

"Open youtube", then "search for x", searches YouTube in the same tab, and the same holds for other sites and apps that have a search of their own.

Seen in Ahan's live session of 2026-12-30: "open youtube", then "search for john mayer" opened a Google search in a new tab. `recipe.fits` let the instant Google command run whenever a browser was in front.

## Check

- **Command:** `uv run pytest -q`
- **Passes when:** it exits 0, with new tests that fail before the change and show, on the practice Mac or with fakes:
  1. on a site with its own search, "search for x" fills that search in the same tab, without Google and without the AI when there is one search field;
  2. on Google, an empty tab or a page without a search, it still searches the web; so do "google x" and "search the web for x" anywhere;
  3. naming another site still goes there;
  4. steps remembered from one site are not replayed on another;
  5. without a planner a known site's own results open;
  6. no new question is asked, and none is lost.

## Limits

- **Files it may change:** `src/silent_dive/recipe.py`, `actions.py`, `live.py`, their tests, `plan/agents-md/AGENTS.md`, this file
- **Most attempts:** 3
- **Needs a person for:** a live session with real sites

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 1 | `recipe.searches_here` decides where a search belongs; one listed search field is filled without the AI; the planner is told the place; site searches are not replayed from memory; without a planner a known site's own results open | Failed: 2 tests of 1890 | Without a planner, "search youtube for cats" on Reddit would have searched Reddit | Only for a search that names no site |
| 2 | That condition, and a test for it | Passed | 1891 passed, 2 skipped (M5 Pro 24 GB, five parts at once). Before the change the new tests failed, the session "open amazon", "search for red shoes" among them | A person tries real sites |

## Result

On the practice Mac "open amazon", then "search for red shoes", stays in the same tab, with no AI call and no question. Claude `sonnet` planned 5 of 5 made-up screens as meant (two search fields on YouTube, a search and a play, a shop with only a Search button, "search the web", Notes), 0.9 to 1.2 s each, one run, before attempt 2, which did not touch the planner.

Not checked: real pages, whose search field may be named or listed otherwise. "Look up x" and "google x" still go to the web everywhere. Without a planner the site's results open in a new tab.
