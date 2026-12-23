"""The test set of longer, real requests (loop: plan/loops/step-3-request-test-set.md).

Each request is mouthed once per person and used only to measure free reading. It is never trained on: `tune.py`
reads only the clip kinds it lists, and `request` is not one of them. No request may be a near-copy of a phrase the
models train on (`phrases.py`) or of a reviewed live take: `is_near_copy` is the rule, `check_list` applies it.
Names are generic: this repo is public.

    uv run python -m silent_dive.requests                                    check the list
    uv run python -m silent_dive.requests --participant p1 --reader pair     read and score p1's takes
    uv run python -m silent_dive.requests --participant p1 --tag req         the same with the models tuned-p1-req*
    uv run python -m silent_dive.requests --merge                            runs/requests-baseline.md from all scores
"""

import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

from . import RECORDINGS, ROOT, RUNS, WEIGHTS
from .clip import NAME, Clip, list_clips
from .phrases import ALLOWED, CLASSIFIER, OFF_LIST
from .score import words as _words  # the scorer's own rule, so a word means the same in both places

REQUESTS = [
    "search the web for the best pizza places near my house",
    "go to wikipedia and look up the moon landing",
    "find a cheap flight to chicago for next weekend",
    "look up how many ounces are in a pound",
    "check the weather in denver for the next three days",
    "find a recipe for banana bread with no eggs",
    "open youtube and search for a guitar lesson for beginners",
    "search for a hotel in seattle under two hundred dollars",
    "translate good morning into spanish and french",
    "tell sam that i will be ten minutes late tonight",
    "write an email to my boss saying i am sick today",
    "text maria that dinner is at seven thirty tomorrow",
    "draft a message to the team about monday's deadline",
    "send my mom a photo of the dog from yesterday",
    "ask jake if he wants to get lunch on thursday",
    "email the landlord that the sink is leaking again",
    "write a short thank you note to the whole team",
    "tell dad i will call him back after work",
    "let anna know the package arrived this morning",
    "add lunch with maria to my schedule for friday at noon",
    "put a dentist visit on my agenda for next tuesday morning",
    "remind me to buy milk when i leave work",
    "move my three o'clock meeting to four thirty tomorrow",
    "what do i have planned for tomorrow afternoon",
    "set a reminder to water the plants every sunday",
    "block off friday morning so nobody books anything",
    "schedule a call with the design team for wednesday",
    "remind me to call the bank before five today",
    "create an event called birthday party on saturday night",
    "make a new note called grocery ideas for this week",
    "write down that the wifi password is on the fridge",
    "make a directory on my desktop called taxes twenty twenty six",
    "locate the spreadsheet named budget draft in my documents",
    "rename the last file i saved to final report",
    "begin a blank page and call it meeting notes",
    "open my latest screenshot and send it to jake",
    "move everything on my desktop into the old stuff folder",
    "find the pdf i downloaded this morning about insurance",
    "save this page as a pdf on my desktop",
    "play some quiet jazz while i work on this report",
    "put on my running playlist and make it louder",
    "skip to the next album and keep the volume low",
    "play the podcast i was listening to yesterday",
    "find a song called blue in green and play it",
    "shuffle my favorite songs from the nineties",
    "pause the video and drop the sound halfway",
    "put on something relaxing for about an hour",
    "turn on do not disturb until three this afternoon",
    "change my screen to dark colors for the evening",
    "make the screen brighter and the font a little larger",
    "connect to the wifi network called home office",
    "shut off the keyboard glow when i am not typing",
    "change my wallpaper to the picture of the mountains",
    "turn on night shift from nine tonight until seven",
    "connect my headphones and set the volume to thirty",
    "show me how much storage i have left",
    "make the mouse speed a bit faster please",
    "use maps to find a coffee shop close to the library",
    "find the fastest way to the airport right now",
    "look up the opening hours of the pharmacy on main street",
    "find a gas station on my way home",
    "how long does it take to drive to the airport",
    "show me restaurants nearby that are open late",
    "find a parking spot near the stadium for tonight",
    "make a python file called weather dot py",
    "open a terminal and go to my projects folder",
    "run the tests and tell me which ones fail",
    "commit my changes with the message fix login bug",
    "bring up the readme in my editor and go to the end",
    "make a new branch called dark mode work",
    "install the requests package for my python project",
    "list the last five commits in this folder",
    "start the development server on port three thousand",
    "format this code and then store it",
    "write a function that adds two numbers and returns the sum",
    "write a paragraph about why sleep matters for students",
    "turn these bullet points into a polite email",
    "summarize this article in two short sentences",
    "fix the spelling mistakes in this paragraph",
    "make this sentence sound friendlier and more professional",
    "write a title for my presentation about solar power",
    "explain what this error message means in plain words",
    "give me a quick plan for studying this weekend",
    "what is twenty percent of three hundred and forty",
    "convert seventy degrees fahrenheit to celsius",
    "name the capital city of australia",
    "how far is the moon from the earth",
    "who won the world cup in twenty eighteen",
    "call my sister and put her on speaker",
    "start a timer for forty five minutes and tell me",
    "wake me at six thirty tomorrow morning",
    "order my usual coffee from the cafe on the corner",
    "put eggs and butter on my shopping list",
    "check if my package from the store has shipped yet",
    "find the receipt from the hardware store in my email",
    "dim the living room lights to thirty percent",
    "lower the thermostat to sixty eight degrees tonight",
    "lock the front door and close the garage",
    "copy the address from this email and paste it into maps",
    "take the numbers from this table and put them in a spreadsheet",
]

NEAR_COPY_SHARE = 0.7  # of the shorter phrase's different words


def _contains(long: list[str], short: list[str]) -> bool:
    return any(long[i : i + len(short)] == short for i in range(len(long) - len(short) + 1))


def is_near_copy(a: str, b: str) -> bool:
    """One phrase runs whole inside the other, or they share 70% of the shorter one's different words."""
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return False
    if _contains(wa, wb) or _contains(wb, wa):
        return True
    short, long = sorted((set(wa), set(wb)), key=len)
    return len(short & long) / len(short) >= NEAR_COPY_SHARE


def trained_phrases() -> list[str]:
    return ALLOWED + OFF_LIST + CLASSIFIER


def check_list(requests: list[str], others: list[str]) -> list[tuple[str, str]]:
    """Every (request, phrase) pair that breaks the rule. Empty means the list is clean."""
    return [(r, o) for r in requests for o in others if is_near_copy(r, o)]


READERS = ("chaplin", "pair", "chaplin-untuned", "pair-untuned")  # untuned: a diagnostic, never a baseline
MIN_TAKES, MAX_SIDE = 100, 8.0  # the loop file's checks 2 and 3 (points). Only Jack and Ahan together change them.
MIN_GAIN = 10.0  # the loop's gain limit: words right, in points, with the paired 95% range above zero
RESAMPLES = 2000


def _resampled(rows: list, rate: Callable[[list], float]) -> tuple[float, float, float]:
    """rate(rows), with a 95% range from resampling the rows."""
    rng = random.Random(0)
    boot = sorted(rate(rng.choices(rows, k=len(rows))) for _ in range(RESAMPLES))
    return rate(rows), boot[int(0.025 * RESAMPLES)], boot[int(0.975 * RESAMPLES) - 1]


def rates(records: dict) -> dict:
    """Words right and whole requests right, each as (rate, low, high). records: clip id -> {"phrase", "text"}."""
    from .score import word_accuracy, words

    pairs = [(r["phrase"], r["text"]) for r in records.values()]
    whole = [words(p) == words(t) for p, t in pairs]
    return {"words": word_accuracy(pairs), "whole": _resampled(whole, lambda x: sum(x) / len(x))}


def size_checks(records: dict) -> list[str]:
    acc, low, high = rates(records)["words"]
    side = round(100 * max(acc - low, high - acc), 6)
    line = lambda ok, text: f"{'PASS' if ok else 'FAIL'}: {text}"
    return [line(len(records) >= MIN_TAKES, f"{len(records)} takes scored, at least {MIN_TAKES} needed"),
            line(side <= MAX_SIDE, f"95% range of words right reaches {side:.1f} points to its wider side, at most {MAX_SIDE:.0f} allowed")]


def look_alikes(share: float = 0.6) -> set[str]:
    """Test requests just under the near-copy line of some training request: the loop's side figure leaves them out."""
    from .train_requests import TRAIN_REQUESTS

    def shared(a: str, b: str) -> float:
        short, long = sorted((set(_words(a)), set(_words(b))), key=len)
        return len(short & long) / len(short)

    return {r for r in REQUESTS if any(shared(r, t) >= share for t in TRAIN_REQUESTS)}


def compare(before: Path, after: Path, without: set[str] = frozenset()) -> tuple[float, float, float]:
    """Gain in words right from one saved readings file to another: (points, low, high), a paired 95% range.

    Each resample scores the same requests in both. The files must cover exactly the same clips.
    """
    from .score import edits, words

    old, new = (json.loads(Path(p).read_text())["clips"] for p in (before, after))
    if not old or {i: r["phrase"] for i, r in old.items()} != {i: r["phrase"] for i, r in new.items()}:
        raise ValueError(f"{before} and {after} do not hold the same clips and phrases")
    rows = [(len(words(r["phrase"])), *(edits(words(r["phrase"]), words(x[i]["text"])) for x in (old, new)))
            for i, r in old.items() if r["phrase"] not in without]
    if not rows:
        raise ValueError("no requests left to compare")
    return _resampled(rows, lambda x: 100 * sum(b - a for _, b, a in x) / sum(n for n, _, _ in x))


def gain_check(gain: float, low: float, high: float) -> str:
    """The loop's limit: at least MIN_GAIN points, and the paired range stays above zero."""
    ok = gain >= MIN_GAIN and low > 0
    return (f"{'PASS' if ok else 'FAIL'}: gain {gain:+.1f} points of words right (95% range {low:+.1f} to {high:+.1f}), "
            f"needs at least {MIN_GAIN:+.0f} with the range above zero")


def weight_files(participant: str, reader: str) -> list[Path]:
    if reader.endswith("-untuned"):
        return [WEIGHTS / "chaplin.pth"] + ([WEIGHTS / "auto_avsr.pth"] if reader.startswith("pair") else [])
    main = RUNS / f"tuned-{participant}.pth"
    return [main, RUNS / f"tuned-{participant}-helper.pth"] if reader == "pair" else [main]


@contextmanager
def open_reader(participant: str, reader: str):
    """Yields read(clip) -> text: the best free reading, by the code the live program uses."""
    if reader.endswith("-untuned"):
        with _untuned_reader(reader.startswith("pair")) as read:
            yield read
        return
    needed = [*weight_files(participant, reader), RUNS / f"tuned-{participant}.json"]
    if missing := [str(p) for p in needed if not p.exists()]:  # load_ranker would fall back to an untuned model
        sys.exit(f"Missing: {', '.join(missing)}. This test is for tuned models only.")
    from .rank import load_ranker
    from .web import load_reader, readings

    if reader == "pair":
        ranker, helper = load_reader(participant)
    else:
        ranker, helper = load_ranker(participant), None
        ranker.model.to("cpu")  # as load_reader does
    try:
        yield lambda clip: next(iter(readings(ranker, clip.mouth(), helper)), "")
    finally:
        if helper:
            helper.shutdown(cancel_futures=True)


@contextmanager
def _untuned_reader(pair: bool):
    """The models as published, with no tuning to anyone (Chaplin, and with it Auto-AVSR read together)."""
    import tempfile
    from types import SimpleNamespace

    import torch

    from .models import Chaplin
    from .pair import start_helper
    from .web import readings

    ranker, helper, tmp = SimpleNamespace(model=Chaplin("cpu")), None, tempfile.TemporaryDirectory()
    try:
        if pair:
            empty = Path(tmp.name) / "none.pth"
            torch.save({}, empty)  # AutoAvsr() loads the published weights; nothing is put on top
            helper = start_helper(empty)
        yield lambda clip: next(iter(readings(ranker, clip.mouth(), helper)), "")
    finally:
        if helper:
            helper.shutdown(cancel_futures=True)
        tmp.cleanup()


def request_clips(participant: str, root: Path) -> list[Clip]:
    """The person's request takes. Stops on a phrase that is not on the list, a repeat, or a take that was not silent and tracked."""
    clips = list_clips(root, participant=participant, kind="request")
    phrases = [c.meta["phrase"] for c in clips]
    if unknown := sorted(set(phrases) - set(REQUESTS)):
        sys.exit(f"Refused: these recorded phrases are not in REQUESTS: {unknown}")
    if len(set(phrases)) < len(phrases):
        sys.exit("Refused: a request was recorded twice. The set has one take of each.")
    if bad := [c.id for c in clips if c.meta["mode"] != "mouthed" or not c.meta.get("silent") or c.meta.get("tracked", 0) < 0.9]:
        sys.exit(f"Refused: not mouthed, not silent or face not tracked: {bad}")
    if not clips:
        sys.exit(f"No request takes of {participant} in {root}. Record them: "
                 f"uv run python -m silent_dive.record --participant {participant} --kind request --part 1")
    return clips


def commit() -> str:
    git = lambda *k: subprocess.run(["git", "-C", str(ROOT), *k], capture_output=True, text=True).stdout.strip()
    return (git("rev-parse", "--short", "HEAD") or "unknown") + (" + uncommitted changes" if git("status", "--porcelain", "src") else "")


def _sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()[:16]


def shown(rate: tuple[float, float, float]) -> str:
    return f"{rate[0]:.1%} ({rate[1]:.1%} to {rate[2]:.1%})"


def score(participant: str, reader: str, root: Path, lighting: str, opener=open_reader, tag: str = "") -> Path:
    """Read every request take, save the readings and print the result. tag: read with tuned-<participant>-<tag>* instead."""
    from .score import mac

    clips, records = request_clips(participant, root), {}
    models, reader_name = (f"{participant}-{tag}", f"{reader}-{tag}") if tag else (participant, reader)
    live = [c.meta["phrase"] for c in list_clips(root, participant=participant, kind="live")]
    if near := check_list(REQUESTS, live):
        print(f"WARNING: {len(near)} near-copies between requests and reviewed live takes. A model tuned on those takes "
              "scores too high here.")
    floor_passed = None  # only a model made by tune_requests.py has one
    if tag and (saved := RUNS / f"tuned-{models}.json").exists():
        floor_passed = json.loads(saved.read_text()).get("floor_passed")
    if floor_passed is False:
        print("WARNING: these models were made with --even-if-floor-fails: the floor on the short commands FAILED. "
              "This reading is for diagnosis only, not a result.")
    with opener(models, reader) as read:
        for n, c in enumerate(clips, 1):
            t = time.perf_counter()
            records[c.id] = {"phrase": c.meta["phrase"], "text": read(c), "seconds": round(time.perf_counter() - t, 2)}
            if n % 10 == 0:
                print(f"{n}/{len(clips)} read", flush=True)
    out = RUNS / "requests-readings" / f"{participant}-{reader_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "participant": participant, "reader": reader_name, "mac": f"{mac()}, {platform.machine()}", "lighting": lighting,
        "date": time.strftime("%Y-%m-%d %H:%M"), "commit": commit(), "live_near_copies": len(near),
        "floor_passed": floor_passed, "weights": {p.name: _sha(p) for p in weight_files(models, reader) if p.exists()}, "clips": records}, indent=1))
    result = rates(records)
    print(f"{participant}, {reader_name}, {len(records)} takes\n  words right: {shown(result['words'])}\n"
          f"  whole requests right: {shown(result['whole'])}", *size_checks(records), f"saved {out}", sep="\n")
    return out


def merge() -> str:
    """One table from every saved baseline file. Each row keeps the Mac, date and commit it was read with."""
    lines = [f"# Free reading of longer requests ({time.strftime('%Y-%m-%d %H:%M')})", "",
             "Mouthed requests that no model was tuned on. 95% ranges from resampling requests.", "",
             "| Person | Reader | Takes | Words right | Whole requests right | Mac | Lighting | Date | Commit |",
             "|---|---|---|---|---|---|---|---|---|"]
    checks = []
    for path in sorted((RUNS / "requests-readings").glob("*.json")):
        run = json.loads(path.read_text())
        name = f"{run['participant']}-{run['reader']}"
        if path.stem != name:  # a copy kept to compare with, not a baseline
            print(f"Left out {path.name}: only <participant>-<reader>.json files are merged.")
            continue
        if {r["phrase"] for r in run["clips"].values()} - set(REQUESTS):
            sys.exit(f"Refused: {path} has phrases that are not in REQUESTS. Score it again.")
        result = rates(run["clips"])
        lines.append(f"| {run['participant']} | {run['reader']} | {len(run['clips'])} | {shown(result['words'])} | {shown(result['whole'])} "
                     f"| {run['mac']} | {run['lighting']} | {run['date']} | {run['commit']} |")
        checks += [f"- {name}: {c}" for c in size_checks(run["clips"])]
        if run.get("floor_passed") is False:
            checks.append(f"- {name}: FLOOR FAILED, diagnosis only: these models were made with --even-if-floor-fails")
        if run["live_near_copies"]:
            checks.append(f"- {name}: WARNING: {run['live_near_copies']} near-copies among this person's reviewed live takes")
    if not checks:
        sys.exit("Nothing to merge. Run with --participant first.")
    text = "\n".join([*lines, "", *checks, ""])
    (RUNS / "requests-baseline.md").write_text(text)
    return text


def main(argv=None, opener=open_reader) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participant")
    ap.add_argument("--reader", choices=READERS, default="pair")
    ap.add_argument("--tag", help="read with the models saved under this name, such as req (tune_requests.py makes them)")
    ap.add_argument("--root", type=Path, default=RECORDINGS)
    ap.add_argument("--lighting", default="not noted")
    ap.add_argument("--merge", action="store_true", help="write runs/requests-baseline.md from the saved readings")
    ap.add_argument("--force", action="store_true", help="replace this person's saved readings")
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"), type=Path,
                    help="gain in words right from one saved readings file to another, against the loop's limit")
    a = ap.parse_args(argv)
    if a.participant and (a.merge or not NAME.fullmatch(a.participant)):
        ap.error("--participant takes a name such as p1, and does not go with --merge")
    if a.tag is not None and (not a.participant or a.compare or a.reader.endswith("-untuned") or a.tag == "untuned"
                              or not NAME.fullmatch(a.tag)):
        ap.error("--tag takes a name such as req, and goes with --participant and a tuned reader")

    bad = check_list(REQUESTS, trained_phrases())
    print(f"{len(REQUESTS)} requests, {len(REQUESTS) * len(trained_phrases())} pairs checked, {len(bad)} near-copies")
    for r, o in bad:
        print(f"  {r!r} ~ {o!r}")
    if bad:
        sys.exit("Refused: the list has near-copies of trained phrases.")
    if a.compare:
        try:
            print(gain_check(*compare(*a.compare)))
            alike = look_alikes()
            if {r["phrase"] for r in json.loads(a.compare[0].read_text())["clips"].values()} - alike:
                gain, low, high = compare(*a.compare, without=alike)
                print(f"Side figure, not a check: without the {len(alike)} test requests most like a training request, "
                      f"gain {gain:+.1f} points (95% range {low:+.1f} to {high:+.1f})")
            if any(json.loads(Path(p).read_text()).get("floor_passed") is False for p in a.compare):
                print("FLOOR FAILED, diagnosis only: a file above was read with models made with --even-if-floor-fails.")
            print("This is the gain check only: the loop also needs the floor on the short commands "
                  "(tune_requests --stage floor) to pass.")
        except (ValueError, OSError, KeyError) as e:
            sys.exit(f"Refused: {e}")
    elif a.merge:
        print(merge() + f"saved {RUNS / 'requests-baseline.md'}")
    elif a.participant:
        old = RUNS / "requests-readings" / f"{a.participant}-{a.reader}{f'-{a.tag}' if a.tag else ''}.json"
        if old.exists() and not a.force:
            sys.exit(f"{old} exists. Copy it to another name if a later model must be compared with it, then use --force.")
        score(a.participant, a.reader, a.root, a.lighting, opener, a.tag or "")


if __name__ == "__main__":
    main()
