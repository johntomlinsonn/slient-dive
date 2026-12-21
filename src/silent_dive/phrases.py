"""What we record and what the ranker may pick from.

A fold is tuned on or tested on as a whole. Look-alike pairs share a fold, so
tuning on one never helps the test of the other.
"""

FOLDS = [
    ["open mail app", "open male app", "scroll down a page", "open the calendar", "turn up the volume",
     "send this message now", "show my recent files", "go to next tab", "find the budget report", "take a screenshot please"],
    ["close this tab", "close this cab", "scroll up a page", "open the downloads folder", "play the next song",
     "reply to the email", "go to previous tab", "start a new document", "turn off the lights", "read my last message"],
    ["copy that link", "copy that ring", "open a new tab", "show me the weather", "pause the music now",
     "save this file again", "move the window left", "search for cheap flights", "call my brother back", "open system settings"],
    ["paste the text here", "baste the text here", "reload this page", "set a five minute timer", "delete the last word",
     "share my screen now", "open the front camera", "what time is it", "make the text bigger", "add milk to my list"],
    ["pin this page", "bin this page", "open the find bar", "switch to dark mode", "print the first page",
     "go back a page", "remind me at noon", "zoom out a little", "create a new folder", "join the team meeting"],
]
COMMANDS = [p for fold in FOLDS for p in fold]

# On the allowed list but never recorded: they make picking the right command harder.
DISTRACTORS = [
    "open safari", "open notes", "open messages", "open the terminal", "open my photos", "open the music app",
    "open maps", "scroll down", "scroll up", "scroll down a lot", "scroll to the top", "next tab", "previous tab",
    "zoom in", "zoom out", "go back", "go forward", "undo that", "redo that", "select all the text",
    "close the window", "hide this window", "make it full screen", "quit this app", "lock my screen",
    "turn down the volume", "play the last song", "skip this song", "start a video call", "end the call",
    "turn off bluetooth", "turn on the lights", "raise the brightness", "lower the brightness", "show my calendar for today",
    "add a meeting tomorrow", "cancel my next meeting", "set an alarm for seven", "stop the timer", "what is the date",
    "write a new email", "forward this email", "mark this as read", "archive this message", "search my notes",
    "translate this page", "bookmark this page", "download this file", "rename this folder", "empty the trash",
]
ALLOWED = COMMANDS + DISTRACTORS

OFF_LIST = [
    "the dog ran across the road", "I had pasta for lunch", "she moved to another city", "rain is good for plants",
    "that movie was too long", "my shoes are still wet", "we should visit them soon", "he forgot his keys again",
    "this coffee tastes strange", "nobody told me about it",
]

IDLE_CLIPS = 10

# Step 4b. Freefall runs each of these without a planner model.
CLASSIFIER = [
    "scroll down a page", "scroll up a page", "go to next tab", "go to previous tab", "open a new tab",
    "reload this page", "open the find bar", "go back a page", "open the calendar", "open system settings",
]


def fold_of(phrase: str) -> int | None:
    return next((i for i, fold in enumerate(FOLDS) if phrase in fold), None)
