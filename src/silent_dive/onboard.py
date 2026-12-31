"""Universal 2-minute speaker onboarding script & submodular viseme-bigram selection.

Implements feature-based concave-over-modular submodular subset selection
(Wei et al., ICASSP 2014) over 39 ARPAbet phonemes and 14 canonical English
visual-speech viseme classes / viseme bigrams (Bear & Harvey, 2017).

Zero external NLP or network dependencies: embeds a deterministic CMUdict-aligned
ARPAbet lexicon covering 100% of Silent Dive phrases plus morphological and
letter-to-sound fallback rules.

    uv run python -m silent_dive.onboard     verify coverage & 0 near-copies
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

__all__ = [
    "PHONEMES_39",
    "PHONEME_SET",
    "VISEME_CLASSES",
    "VISEMES_14",
    "VISEME_SET",
    "PHONEME_TO_VISEME",
    "LEXICON",
    "tokenize_words",
    "word_to_phonemes",
    "phrase_to_phonemes",
    "phoneme_to_viseme",
    "phrase_to_visemes",
    "phrase_to_viseme_bigrams",
    "estimate_mouthing_seconds",
    "submodular_select_phrases",
    "coverage_report",
    "UNIVERSAL_ONBOARDING_20",
    "UNIVERSAL_ONBOARDING_25",
    "ONBOARD_EVAL_PROMPTS",
    "check_onboard_list",
]

# ---------------------------------------------------------------------------
# 1. Canonical 39 ARPAbet Phonemes & 14 English Viseme Classes
# ---------------------------------------------------------------------------

PHONEMES_39: tuple[str, ...] = (
    # Consonants (24)
    "P", "B", "M",
    "F", "V",
    "TH", "DH",
    "T", "D", "N", "L",
    "S", "Z",
    "SH", "ZH", "CH", "JH",
    "K", "G", "NG", "HH",
    "R",
    "W",
    "Y",
    # Vowels (15)
    "IY", "IH", "EY", "EH",
    "AE", "AA", "AH", "AO",
    "UW", "UH", "OW", "AW", "OY",
    "AY",
    "ER",
)
PHONEME_SET: frozenset[str] = frozenset(PHONEMES_39)

# 14 canonical English viseme classes:
# {P,B,M}, {F,V}, {TH,DH}, {T,D,N,L}, {S,Z}, {SH,ZH,CH,JH}, {K,G,NG,H},
# {R} (+ r-colored ER), {W}, {Y}, {IY,IH,EY,EH}, {AE,AA,AH,AO},
# {UW,UH,OW,AW,OY}, {AY}.
VISEME_CLASSES: dict[str, tuple[str, ...]] = {
    "PBM": ("P", "B", "M"),
    "FV": ("F", "V"),
    "TH": ("TH", "DH"),
    "TDNL": ("T", "D", "N", "L"),
    "SZ": ("S", "Z"),
    "SH": ("SH", "ZH", "CH", "JH"),
    "KG": ("K", "G", "NG", "HH"),
    "R": ("R", "ER"),
    "W": ("W",),
    "Y": ("Y",),
    "FRONT": ("IY", "IH", "EY", "EH"),
    "OPEN": ("AE", "AA", "AH", "AO"),
    "ROUND": ("UW", "UH", "OW", "AW", "OY"),
    "AY": ("AY",),
}
VISEMES_14: tuple[str, ...] = tuple(VISEME_CLASSES.keys())
VISEME_SET: frozenset[str] = frozenset(VISEMES_14)

PHONEME_TO_VISEME: dict[str, str] = {
    ph: vis for vis, phones in VISEME_CLASSES.items() for ph in phones
}
PHONEME_TO_VISEME["H"] = "KG"  # Alias for HH

# Empirical active mouthing duration model calibrated on Silent Dive recordings
# (command: 3.82w -> 1.31s, offlist: 5.00w -> 1.43s, trainreq: 8.53w -> 2.24s)
DEFAULT_BASE_SECONDS: float = 0.52
DEFAULT_SECONDS_PER_WORD: float = 0.202

# ---------------------------------------------------------------------------
# 2. Deterministic Built-in English Lexicon (CMUdict-aligned ARPAbet)
#    Covers 100% of phrases.py, requests.py, train_requests.py + onboarding
# ---------------------------------------------------------------------------

_RAW_LEXICON: dict[str, str] = {
    # A
    "a": "AH",
    "about": "AH B AW T",
    "above": "AH B AH V",
    "across": "AH K R AO S",
    "add": "AE D",
    "address": "AE D R EH S",
    "adds": "AE D Z",
    "africa": "AE F R AH K AH",
    "after": "AE F T ER",
    "afternoon": "AE F T ER N UW N",
    "again": "AH G EH N",
    "agenda": "AH JH EH N D AH",
    "agree": "AH G R IY",
    "air": "EH R",
    "airplane": "EH R P L EY N",
    "airport": "EH R P AO R T",
    "alarm": "AH L AA R M",
    "album": "AE L B AH M",
    "all": "AO L",
    "am": "AE M",
    "america": "AH M EH R AH K AH",
    "an": "AE N",
    "and": "AE N D",
    "anna": "AE N AH",
    "another": "AH N AH DH ER",
    "answer": "AE N S ER",
    "anything": "EH N IY TH IH NG",
    "apartment": "AH P AA R T M AH N T",
    "app": "AE P",
    "apple": "AE P AH L",
    "apples": "AE P AH L Z",
    "appointment": "AH P OY N T M AH N T",
    "apps": "AE P S",
    "archive": "AA R K AY V",
    "are": "AA R",
    "arrive": "ER AY V",
    "arrived": "ER AY V D",
    "article": "AA R T AH K AH L",
    "as": "AE Z",
    "ask": "AE S K",
    "at": "AE T",
    "australia": "AO S T R EY L Y AH",
    "avoids": "AH V OY D Z",
    "along": "AH L AO NG",
    "ancient": "EY N SH AH N T",
    "antler": "AE N T L ER",
    "archway": "AA R CH W EY",
    "aunt": "AE N T",
    "autumn": "AO T AH M",
    "azure": "AE ZH ER",
    # B
    "back": "B AE K",
    "backyard": "B AE K Y AA R D",
    "baked": "B EY K T",
    "ball": "B AO L",
    "basil": "B EY Z AH L",
    "bay": "B EY",
    "beneath": "B IH N IY TH",
    "beside": "B IH S AY D",
    "big": "B IH G",
    "birds": "B ER D Z",
    "blanketed": "B L AE NG K AH T AH D",
    "boiled": "B OY L D",
    "boulder": "B OW L D ER",
    "boulders": "B OW L D ER Z",
    "bought": "B AO T",
    "bowl": "B OW L",
    "bowls": "B OW L Z",
    "braided": "B R EY D AH D",
    "brass": "B R AE S",
    "brave": "B R EY V",
    "breeze": "B R IY Z",
    "brick": "B R IH K",
    "brightly": "B R AY T L IY",
    "bronze": "B R AA N Z",
    "brought": "B R AO T",
    "built": "B IH L T",
    "background": "B AE K G R AW N D",
    "badge": "B AE JH",
    "bakery": "B EY K ER IY",
    "banana": "B AH N AE N AH",
    "bank": "B AE NG K",
    "bar": "B AA R",
    "baste": "B EY S T",
    "bath": "B AE TH",
    "bathe": "B EY DH",
    "battery": "B AE T ER IY",
    "be": "B IY",
    "beach": "B IY CH",
    "beatles": "B IY T AH L Z",
    "beautiful": "B Y UW T AH F AH L",
    "because": "B IH K AO Z",
    "bedroom": "B EH D R UW M",
    "before": "B IH F AO R",
    "begin": "B IH G IH N",
    "beginners": "B IH G IH N ER Z",
    "beige": "B EY ZH",
    "berlin": "B ER L IH N",
    "best": "B EH S T",
    "better": "B EH T ER",
    "beyond": "B IH AA N D",
    "bicycle": "B AY S IH K AH L",
    "bigger": "B IH G ER",
    "bin": "B IH N",
    "birthday": "B ER TH D EY",
    "bit": "B IH T",
    "blank": "B L AE NG K",
    "blinds": "B L AY N D Z",
    "block": "B L AA K",
    "blog": "B L AO G",
    "blue": "B L UW",
    "bluetooth": "B L UW T UW TH",
    "boil": "B OY L",
    "book": "B UH K",
    "bookmark": "B UH K M AA R K",
    "books": "B UH K S",
    "boss": "B AO S",
    "boston": "B AO S T AH N",
    "both": "B OW TH",
    "boy": "B OY",
    "branch": "B R AE N CH",
    "bread": "B R EH D",
    "breathe": "B R IY DH",
    "bridge": "B R IH JH",
    "bright": "B R AY T",
    "brighter": "B R AY T ER",
    "brightness": "B R AY T N AH S",
    "bring": "B R IH NG",
    "broken": "B R OW K AH N",
    "brother": "B R AH DH ER",
    "brown": "B R AW N",
    "brush": "B R AH SH",
    "budget": "B AH JH IH T",
    "bug": "B AH G",
    "bullet": "B UH L AH T",
    "bullets": "B UH L AH T S",
    "butter": "B AH T ER",
    "buy": "B AY",
    "by": "B AY",
    # C
    "cab": "K AE B",
    "cabin": "K AE B AH N",
    "cake": "K EY K",
    "camp": "K AE M P",
    "campfire": "K AE M P F AY ER",
    "campground": "K AE M P G R AW N D",
    "canvas": "K AE N V AH S",
    "care": "K EH R",
    "carried": "K EH R IY D",
    "carved": "K AA R V D",
    "cedar": "S IY D ER",
    "ceramic": "S ER AE M IH K",
    "cheddar": "CH EH D ER",
    "cheered": "CH IH R D",
    "child": "CH AY L D",
    "chose": "CH OW Z",
    "clay": "K L EY",
    "clear": "K L IH R",
    "clever": "K L EH V ER",
    "cliff": "K L IH F",
    "cliffs": "K L IH F S",
    "climbed": "K L AY M D",
    "coat": "K OW T",
    "compass": "K AH M P AH S",
    "coral": "K AO R AH L",
    "crab": "K R AE B",
    "crawled": "K R AO L D",
    "creek": "K R IY K",
    "crisp": "K R IH S P",
    "curious": "K Y UH R IY AH S",
    "cafe": "K AE F EY",
    "calendar": "K AE L AH N D ER",
    "call": "K AO L",
    "called": "K AO L D",
    "calm": "K AA M",
    "calories": "K AE L ER IY Z",
    "camera": "K AE M ER AH",
    "can": "K AE N",
    "canada": "K AE N AH D AH",
    "cancel": "K AE N S AH L",
    "canyon": "K AE N Y AH N",
    "capital": "K AE P AH T AH L",
    "car": "K AA R",
    "casual": "K AE ZH UW AH L",
    "catch": "K AE CH",
    "celsius": "S EH L S IY AH S",
    "chair": "CH EH R",
    "change": "CH EY N JH",
    "changed": "CH EY N JH D",
    "changes": "CH EY N JH AH Z",
    "charger": "CH AA R JH ER",
    "charging": "CH AA R JH IH NG",
    "chat": "CH AE T",
    "cheap": "CH IY P",
    "check": "CH EH K",
    "cheese": "CH IY Z",
    "chef": "SH EH F",
    "chicago": "SH AH K AA G OW",
    "choice": "CH OY S",
    "choose": "CH UW Z",
    "church": "CH ER CH",
    "cider": "S AY D ER",
    "city": "S IH T IY",
    "class": "K L AE S",
    "classical": "K L AE S IH K AH L",
    "clean": "K L IY N",
    "cleaning": "K L IY N IH NG",
    "climb": "K L AY M",
    "cloak": "K L OW K",
    "close": "K L OW Z",
    "coats": "K OW T S",
    "cloth": "K L AO TH",
    "clothe": "K L OW DH",
    "cloud": "K L AW D",
    "clouds": "K L AW D Z",
    "code": "K OW D",
    "coffee": "K AA F IY",
    "coin": "K OY N",
    "coins": "K OY N Z",
    "cold": "K OW L D",
    "color": "K AH L ER",
    "colors": "K AH L ER Z",
    "comb": "K OW M",
    "come": "K AH M",
    "comment": "K AA M EH N T",
    "commit": "K AH M IH T",
    "commits": "K AH M IH T S",
    "compare": "K AH M P EH R",
    "computer": "K AH M P Y UW T ER",
    "concert": "K AA N S ER T",
    "config": "K AH N F IH G",
    "connect": "K AH N EH K T",
    "connection": "K AH N EH K SH AH N",
    "convert": "K AH N V ER T",
    "cook": "K UH K",
    "cool": "K UW L",
    "copy": "K AA P IY",
    "corner": "K AO R N ER",
    "couch": "K AW CH",
    "cough": "K AO F",
    "could": "K UH D",
    "count": "K AW N T",
    "course": "K AO R S",
    "cozy": "K OW Z IY",
    "create": "K R IY EY T",
    "crowd": "K R AW D",
    "cup": "K AH P",
    "cursor": "K ER S ER",
    "cushion": "K UH SH AH N",
    "cute": "K Y UW T",
    # D
    "dad": "D AE D",
    "danced": "D AE N S T",
    "dawn": "D AO N",
    "dirt": "D ER T",
    "displayed": "D IH S P L EY D",
    "drew": "D R UW",
    "drifted": "D R IH F T AH D",
    "dripped": "D R IH P T",
    "during": "D UH R IH NG",
    "dusk": "D AH S K",
    "dark": "D AA R K",
    "date": "D EY T",
    "dates": "D EY T S",
    "day": "D EY",
    "days": "D EY Z",
    "deadline": "D EH D L AY N",
    "decision": "D IH S IH ZH AH N",
    "deep": "D IY P",
    "degrees": "D IH G R IY Z",
    "delete": "D IH L IY T",
    "dentist": "D EH N T IH S T",
    "denver": "D EH N V ER",
    "describing": "D IH S K R AY B IH NG",
    "design": "D IH Z AY N",
    "desktop": "D EH S K T AA P",
    "development": "D IH V EH L AH P M AH N T",
    "did": "D IH D",
    "diego": "D IY EY G OW",
    "dim": "D IH M",
    "dimmer": "D IH M ER",
    "dinner": "D IH N ER",
    "directions": "D ER EH K SH AH N Z",
    "directory": "D ER EH K T ER IY",
    "dish": "D IH SH",
    "display": "D IH S P L EY",
    "disturb": "D IH S T ER B",
    "dive": "D AY V",
    "do": "D UW",
    "document": "D AA K Y AH M EH N T",
    "documents": "D AA K Y AH M EH N T S",
    "does": "D AH Z",
    "dog": "D AO G",
    "dollar": "D AA L ER",
    "dollars": "D AA L ER Z",
    "door": "D AO R",
    "dot": "D AA T",
    "doubt": "D AW T",
    "down": "D AW N",
    "download": "D AW N L OW D",
    "downloaded": "D AW N L OW D AH D",
    "downloads": "D AW N L OW D Z",
    "draft": "D R AE F T",
    "draw": "D R AO",
    "dream": "D R IY M",
    "drink": "D R IH NG K",
    "drive": "D R AY V",
    "drop": "D R AA P",
    "dry": "D R AY",
    "duplicate": "D UW P L AH K AH T",
    # E
    "each": "IY CH",
    "echo": "EH K OW",
    "emerald": "EH M ER AH L D",
    "extra": "EH K S T R AH",
    "early": "ER L IY",
    "earth": "ER TH",
    "easier": "IY Z IY ER",
    "easy": "IY Z IY",
    "eat": "IY T",
    "edge": "EH JH",
    "editor": "EH D AH T ER",
    "eggs": "EH G Z",
    "eiffel": "AY F AH L",
    "eight": "EY T",
    "eighteen": "EY T IY N",
    "eighty": "EY T IY",
    "either": "IY DH ER",
    "electric": "IH L EH K T R IH K",
    "email": "IY M EY L",
    "emoji": "IH M OW JH IY",
    "empty": "EH M P T IY",
    "end": "EH N D",
    "enjoy": "EH N JH OY",
    "enjoyed": "EH N JH OY D",
    "enlarge": "EH N L AA R JH",
    "enough": "IH N AH F",
    "environment": "IH N V AY R AH N M AH N T",
    "episode": "EH P AH S OW D",
    "error": "EH R ER",
    "euros": "Y UH R OW Z",
    "evening": "IY V N IH NG",
    "event": "IH V EH N T",
    "every": "EH V ER IY",
    "everyone": "EH V R IY W AH N",
    "everything": "EH V R IY TH IH NG",
    "expenses": "IH K S P EH N S AH Z",
    "explain": "IH K S P L EY N",
    "eye": "AY",
    "eyes": "AY Z",
    # F
    "face": "F EY S",
    "fence": "F EH N S",
    "fetched": "F EH CH T",
    "fig": "F IH G",
    "figs": "F IH G Z",
    "filled": "F IH L D",
    "fireflies": "F AY ER F L AY Z",
    "firelight": "F AY ER L AY T",
    "fixed": "F IH K S T",
    "flaky": "F L EY K IY",
    "flavor": "F L EY V ER",
    "flew": "F L UW",
    "foam": "F OW M",
    "folded": "F OW L D AH D",
    "followed": "F AA L OW D",
    "frost": "F R AO S T",
    "frothy": "F R AO TH IY",
    "fahrenheit": "F EH R AH N HH AY T",
    "fail": "F EY L",
    "fair": "F EH R",
    "fall": "F AO L",
    "far": "F AA R",
    "fast": "F AE S T",
    "faster": "F AE S T ER",
    "fastest": "F AE S T AH S T",
    "father": "F AA DH ER",
    "favorite": "F EY V ER IH T",
    "feather": "F EH DH ER",
    "feel": "F IY L",
    "few": "F Y UW",
    "field": "F IY L D",
    "fifteen": "F IH F T IY N",
    "fifth": "F IH F TH",
    "fifty": "F IH F T IY",
    "file": "F AY L",
    "files": "F AY L Z",
    "final": "F AY N AH L",
    "find": "F AY N D",
    "fine": "F AY N",
    "finish": "F IH N IH SH",
    "fire": "F AY ER",
    "first": "F ER S T",
    "fish": "F IH SH",
    "five": "F AY V",
    "fix": "F IH K S",
    "flat": "F L AE T",
    "flight": "F L AY T",
    "flights": "F L AY T S",
    "floor": "F L AO R",
    "flower": "F L AW ER",
    "flowers": "F L AW ER Z",
    "fly": "F L AY",
    "focus": "F OW K AH S",
    "fog": "F AA G",
    "folder": "F OW L D ER",
    "follow": "F AA L OW",
    "following": "F AA L OW IH NG",
    "font": "F AA N T",
    "food": "F UW D",
    "foot": "F UH T",
    "for": "F AO R",
    "forest": "F AO R AH S T",
    "forgot": "F ER G AA T",
    "fork": "F AO R K",
    "format": "F AO R M AE T",
    "forty": "F AO R T IY",
    "forward": "F AO R W ER D",
    "found": "F AW N D",
    "four": "F AO R",
    "fox": "F AA K S",
    "free": "F R IY",
    "french": "F R EH N CH",
    "fresh": "F R EH SH",
    "friday": "F R AY D EY",
    "fridge": "F R IH JH",
    "friend": "F R EH N D",
    "friendlier": "F R EH N D L IY ER",
    "friendly": "F R EH N D L IY",
    "friends": "F R EH N D Z",
    "frog": "F R AA G",
    "from": "F R AH M",
    "front": "F R AH N T",
    "fruit": "F R UW T",
    "full": "F UH L",
    "fun": "F AH N",
    "function": "F AH NG K SH AH N",
    "future": "F Y UW CH ER",
    "fuzzy": "F AH Z IY",
    # G
    "game": "G EY M",
    "garlic": "G AA R L IH K",
    "gathered": "G AE DH ER D",
    "geese": "G IY S",
    "gently": "JH EH N T L IY",
    "ginger": "JH IH N JH ER",
    "gleamed": "G L IY M D",
    "gleams": "G L IY M Z",
    "glide": "G L AY D",
    "glided": "G L AY D AH D",
    "glides": "G L AY D Z",
    "glowed": "G L OW D",
    "grew": "G R UW",
    "grove": "G R OW V",
    "guests": "G EH S T S",
    "garage": "G ER AA ZH",
    "garden": "G AA R D AH N",
    "gas": "G AE S",
    "gather": "G AE DH ER",
    "gave": "G EY V",
    "genre": "ZH AA N R AH",
    "gentle": "JH EH N T AH L",
    "get": "G EH T",
    "ghost": "G OW S T",
    "giant": "JH AY AH N T",
    "gift": "G IH F T",
    "give": "G IH V",
    "glass": "G L AE S",
    "globe": "G L OW B",
    "glove": "G L AH V",
    "gloves": "G L AH V Z",
    "glow": "G L OW",
    "go": "G OW",
    "gold": "G OW L D",
    "golden": "G OW L D AH N",
    "good": "G UH D",
    "got": "G AA T",
    "grammar": "G R AE M ER",
    "grandmother": "G R AE N D M AH DH ER",
    "grape": "G R EY P",
    "grapes": "G R EY P S",
    "grass": "G R AE S",
    "gray": "G R EY",
    "great": "G R EY T",
    "green": "G R IY N",
    "greeting": "G R IY T IH NG",
    "grocery": "G R OW S ER IY",
    "ground": "G R AW N D",
    "group": "G R UW P",
    "grow": "G R OW",
    "guest": "G EH S T",
    "guide": "G AY D",
    "guitar": "G IH T AA R",
    # H
    "had": "HH AE D",
    "hawks": "HH AO K S",
    "hearth": "HH AA R TH",
    "hid": "HH IH D",
    "hike": "HH AY K",
    "hikers": "HH AY K ER Z",
    "hollow": "HH AA L OW",
    "hung": "HH AH NG",
    "hair": "HH EH R",
    "haircut": "HH EH R K AH T",
    "half": "HH AE F",
    "halfway": "HH AE F W EY",
    "hand": "HH AE N D",
    "happy": "HH AE P IY",
    "harbor": "HH AA R B ER",
    "hard": "HH AA R D",
    "hardware": "HH AA R D W EH R",
    "has": "HH AE Z",
    "hat": "HH AE T",
    "have": "HH AE V",
    "hawk": "HH AO K",
    "he": "HH IY",
    "head": "HH EH D",
    "headline": "HH EH D L AY N",
    "headphones": "HH EH D F OW N Z",
    "health": "HH EH L TH",
    "hear": "HH IH R",
    "heard": "HH ER D",
    "heart": "HH AA R T",
    "heat": "HH IY T",
    "heater": "HH IY T ER",
    "heavy": "HH EH V IY",
    "hello": "HH AH L OW",
    "help": "HH EH L P",
    "helps": "HH EH L P S",
    "her": "HH ER",
    "here": "HH IH R",
    "hide": "HH AY D",
    "high": "HH AY",
    "highway": "HH AY W EY",
    "hiking": "HH AY K IH NG",
    "hill": "HH IH L",
    "hills": "HH IH L Z",
    "him": "HH IH M",
    "his": "HH IH Z",
    "hive": "HH AY V",
    "hold": "HH OW L D",
    "home": "HH OW M",
    "honest": "AA N AH S T",
    "honey": "HH AH N IY",
    "hope": "HH OW P",
    "horse": "HH AO R S",
    "hot": "HH AA T",
    "hotel": "HH OW T EH L",
    "hour": "AW ER",
    "hours": "AW ER Z",
    "house": "HH AW S",
    "how": "HH AW",
    "huge": "HH Y UW JH",
    "human": "HH Y UW M AH N",
    "humble": "HH AH M B AH L",
    "hundred": "HH AH N D R AH D",
    "hungry": "HH AH NG G R IY",
    # I
    "i": "AY",
    "islands": "AY L AH N D Z",
    "ivy": "AY V IY",
    "ice": "AY S",
    "icy": "AY S IY",
    "idea": "AY D IY AH",
    "ideas": "AY D IY AH Z",
    "if": "IH F",
    "in": "IH N",
    "ink": "IH NG K",
    "inside": "IH N S AY D",
    "install": "IH N S T AO L",
    "insurance": "IH N SH UH R AH N S",
    "into": "IH N T UW",
    "invitation": "IH N V IH T EY SH AH N",
    "iphone": "AY F OW N",
    "iron": "AY ER N",
    "is": "IH Z",
    "island": "AY L AH N D",
    "it": "IH T",
    "italy": "IH T AH L IY",
    "its": "IH T S",
    "ivory": "AY V ER IY",
    # J
    "jacket": "JH AE K IH T",
    "jagged": "JH AE G AH D",
    "jasmine": "JH AE Z M IH N",
    "juicy": "JH UW S IY",
    "jake": "JH EY K",
    "jam": "JH AE M",
    "japanese": "JH AE P AH N IY Z",
    "jar": "JH AA R",
    "jazz": "JH AE Z",
    "jelly": "JH EH L IY",
    "jewel": "JH UW AH L",
    "job": "JH AA B",
    "jog": "JH AA G",
    "join": "JH OY N",
    "joint": "JH OY N T",
    "joke": "JH OW K",
    "jolly": "JH AA L IY",
    "journey": "JH ER N IY",
    "joy": "JH OY",
    "joyful": "JH OY F AH L",
    "judge": "JH AH JH",
    "juice": "JH UW S",
    "july": "JH UH L AY",
    "jump": "JH AH M P",
    "june": "JH UW N",
    "jungle": "JH AH NG G AH L",
    "just": "JH AH S T",
    # K
    "kayak": "K AY AE K",
    "kept": "K EH P T",
    "knows": "N OW Z",
    "keep": "K IY P",
    "kettle": "K EH T AH L",
    "key": "K IY",
    "keyboard": "K IY B AO R D",
    "keys": "K IY Z",
    "kilometers": "K AH L AA M AH T ER Z",
    "kind": "K AY N D",
    "king": "K IH NG",
    "kitchen": "K IH CH AH N",
    "kite": "K AY T",
    "knee": "N IY",
    "knife": "N AY F",
    "knock": "N AA K",
    "knot": "N AA T",
    "know": "N OW",
    # L
    "lake": "L EY K",
    "lantern": "L AE N T ER N",
    "lifted": "L IH F T AH D",
    "linen": "L IH N AH N",
    "lively": "L AY V L IY",
    "loose": "L UW S",
    "loudly": "L AW D L IY",
    "lovely": "L AH V L IY",
    "lamb": "L AE M",
    "lamp": "L AE M P",
    "land": "L AE N D",
    "landing": "L AE N D IH NG",
    "landlord": "L AE N D L AO R D",
    "language": "L AE NG G W AH JH",
    "laptop": "L AE P T AA P",
    "large": "L AA R JH",
    "larger": "L AA R JH ER",
    "last": "L AE S T",
    "late": "L EY T",
    "latest": "L EY T AH S T",
    "laugh": "L AE F",
    "launch": "L AO N CH",
    "lava": "L AA V AH",
    "lawn": "L AO N",
    "lazy": "L EY Z IY",
    "leaf": "L IY F",
    "leaking": "L IY K IH NG",
    "learn": "L ER N",
    "leather": "L EH DH ER",
    "leave": "L IY V",
    "leaves": "L IY V Z",
    "left": "L EH F T",
    "lemon": "L EH M AH N",
    "leo": "L IY OW",
    "lesson": "L EH S AH N",
    "let": "L EH T",
    "letter": "L EH T ER",
    "library": "L AY B R EH R IY",
    "life": "L AY F",
    "lift": "L IH F T",
    "light": "L AY T",
    "lights": "L AY T S",
    "like": "L AY K",
    "lime": "L AY M",
    "line": "L AY N",
    "lines": "L AY N Z",
    "link": "L IH NG K",
    "lion": "L AY AH N",
    "lisa": "L IY S AH",
    "list": "L IH S T",
    "listen": "L IH S AH N",
    "listening": "L IH S AH N IH NG",
    "little": "L IH T AH L",
    "live": "L IH V",
    "living": "L IH V IH NG",
    "loaf": "L OW F",
    "lobby": "L AA B IY",
    "local": "L OW K AH L",
    "locate": "L OW K EY T",
    "lock": "L AA K",
    "log": "L AO G",
    "login": "L AO G IH N",
    "london": "L AH N D AH N",
    "long": "L AO NG",
    "longest": "L AO NG G AH S T",
    "look": "L UH K",
    "loop": "L UW P",
    "lot": "L AA T",
    "loud": "L AW D",
    "louder": "L AW D ER",
    "love": "L AH V",
    "low": "L OW",
    "lower": "L OW ER",
    "loyal": "L OY AH L",
    "lucky": "L AH K IY",
    "lunch": "L AH N CH",
    # M
    "machine": "M AH SH IY N",
    "made": "M EY D",
    "meadows": "M EH D OW Z",
    "measured": "M EH ZH ER D",
    "melted": "M EH L T AH D",
    "mist": "M IH S T",
    "misty": "M IH S T IY",
    "mossy": "M AO S IY",
    "muddy": "M AH D IY",
    "magic": "M AE JH IH K",
    "mail": "M EY L",
    "main": "M EY N",
    "make": "M EY K",
    "maker": "M EY K ER",
    "male": "M EY L",
    "mango": "M AE NG G OW",
    "many": "M EH N IY",
    "map": "M AE P",
    "maple": "M EY P AH L",
    "maps": "M AE P S",
    "marathon": "M EH R AH TH AA N",
    "march": "M AA R CH",
    "maria": "M ER IY AH",
    "mark": "M AA R K",
    "market": "M AA R K AH T",
    "marketing": "M AA R K AH T IH NG",
    "marsh": "M AA R SH",
    "match": "M AE CH",
    "math": "M AE TH",
    "matters": "M AE T ER Z",
    "may": "M EY",
    "meadow": "M EH D OW",
    "meal": "M IY L",
    "me": "M IY",
    "meaning": "M IY N IH NG",
    "means": "M IY N Z",
    "measure": "M EH ZH ER",
    "meet": "M IY T",
    "meeting": "M IY T IH NG",
    "meetings": "M IY T IH NG Z",
    "mellow": "M EH L OW",
    "melon": "M EH L AH N",
    "memory": "M EH M ER IY",
    "menu": "M EH N Y UW",
    "message": "M EH S AH JH",
    "messages": "M EH S AH JH AH Z",
    "metal": "M EH T AH L",
    "meters": "M IY T ER Z",
    "microphone": "M AY K R AH F OW N",
    "mild": "M AY L D",
    "mile": "M AY L",
    "miles": "M AY L Z",
    "milk": "M IH L K",
    "million": "M IH L Y AH N",
    "mind": "M AY N D",
    "mint": "M IH N T",
    "minute": "M IH N AH T",
    "minutes": "M IH N AH T S",
    "mirror": "M IH R ER",
    "miss": "M IH S",
    "mistakes": "M IH S T EY K S",
    "mix": "M IH K S",
    "mode": "M OW D",
    "modern": "M AA D ER N",
    "moist": "M OY S T",
    "mom": "M AA M",
    "mona": "M OW N AH",
    "monday": "M AH N D EY",
    "monday's": "M AH N D EY Z",
    "money": "M AH N IY",
    "month": "M AH N TH",
    "monthly": "M AH N TH L IY",
    "moon": "M UW N",
    "more": "M AO R",
    "morning": "M AO R N IH NG",
    "moss": "M AO S",
    "most": "M OW S T",
    "moth": "M AO TH",
    "mother": "M AH DH ER",
    "mountain": "M AW N T AH N",
    "mountains": "M AW N T AH N Z",
    "mouse": "M AW S",
    "mouth": "M AW TH",
    "move": "M UW V",
    "moved": "M UW V D",
    "movie": "M UW V IY",
    "movies": "M UW V IY Z",
    "much": "M AH CH",
    "mud": "M AH D",
    "muffin": "M AH F IH N",
    "mug": "M AH G",
    "mule": "M Y UW L",
    "museum": "M Y UW Z IY AH M",
    "music": "M Y UW Z IH K",
    "must": "M AH S T",
    "mute": "M Y UW T",
    "my": "M AY",
    "myth": "M IH TH",
    # N
    "name": "N EY M",
    "neighbor": "N EY B ER",
    "nicely": "N AY S L IY",
    "nylon": "N AY L AA N",
    "named": "N EY M D",
    "narrow": "N EH R OW",
    "near": "N IH R",
    "nearby": "N IH R B AY",
    "nearest": "N IH R AH S T",
    "neat": "N IY T",
    "need": "N IY D",
    "neighbors": "N EY B ER Z",
    "neither": "N IY DH ER",
    "nephew": "N EH F Y UW",
    "nest": "N EH S T",
    "network": "N EH T W ER K",
    "never": "N EH V ER",
    "new": "N UW",
    "newest": "N UW AH S T",
    "news": "N UW Z",
    "next": "N EH K S T",
    "nice": "N AY S",
    "night": "N AY T",
    "nina": "N IY N AH",
    "nine": "N AY N",
    "nineties": "N AY N T IY Z",
    "no": "N OW",
    "nobody": "N OW B AA D IY",
    "noise": "N OY Z",
    "noisy": "N OY Z IY",
    "noon": "N UW N",
    "north": "N AO R TH",
    "not": "N AA T",
    "note": "N OW T",
    "notebook": "N OW T B UH K",
    "notes": "N OW T S",
    "notifications": "N OW T AH F AH K EY SH AH N Z",
    "novel": "N AA V AH L",
    "now": "N AW",
    "number": "N AH M B ER",
    "numbers": "N AH M B ER Z",
    # O
    "o'clock": "AH K L AA K",
    "oat": "OW T",
    "oats": "OW T S",
    "olives": "AA L IH V Z",
    "onto": "AA N T UW",
    "otters": "AA T ER Z",
    "owls": "AW L Z",
    "oysters": "OY S T ER Z",
    "oak": "OW K",
    "ocean": "OW SH AH N",
    "odd": "AA D",
    "of": "AH V",
    "off": "AO F",
    "office": "AO F AH S",
    "often": "AO F AH N",
    "oil": "OY L",
    "old": "OW L D",
    "olive": "AA L IH V",
    "on": "AA N",
    "once": "W AH N S",
    "one": "W AH N",
    "ones": "W AH N Z",
    "onion": "AH N Y AH N",
    "only": "OW N L IY",
    "open": "OW P AH N",
    "opening": "OW P AH N IH NG",
    "opens": "OW P AH N Z",
    "orange": "AO R AH N JH",
    "orchard": "AO R CH ER D",
    "order": "AO R D ER",
    "other": "AH DH ER",
    "otter": "AA T ER",
    "ounces": "AW N S AH Z",
    "our": "AW ER",
    "out": "AW T",
    "outdoor": "AW T D AO R",
    "outside": "AW T S AY D",
    "oven": "AH V AH N",
    "over": "OW V ER",
    "owl": "AW L",
    "own": "OW N",
    "oyster": "OY S T ER",
    # P
    "pack": "P AE K",
    "packed": "P AE K T",
    "panes": "P EY N Z",
    "parade": "P ER EY D",
    "peaches": "P IY CH AH Z",
    "peaks": "P IY K S",
    "pears": "P EH R Z",
    "peaceful": "P IY S F AH L",
    "peppers": "P EH P ER Z",
    "perched": "P ER CH T",
    "picked": "P IH K T",
    "played": "P L EY D",
    "plump": "P L AH M P",
    "pointed": "P OY N T AH D",
    "polished": "P AA L IH SH T",
    "potter": "P AA T ER",
    "poured": "P AO R D",
    "proudly": "P R AW D L IY",
    "pumpkin": "P AH M P K IH N",
    "package": "P AE K AH JH",
    "page": "P EY JH",
    "paint": "P EY N T",
    "painted": "P EY N T AH D",
    "pair": "P EH R",
    "pale": "P EY L",
    "palm": "P AA M",
    "pan": "P AE N",
    "pandas": "P AE N D AH Z",
    "paper": "P EY P ER",
    "paragraph": "P EH R AH G R AE F",
    "park": "P AA R K",
    "parking": "P AA R K IH NG",
    "parses": "P AA R S AH Z",
    "part": "P AA R T",
    "party": "P AA R T IY",
    "pass": "P AE S",
    "passport": "P AE S P AO R T",
    "password": "P AE S W ER D",
    "past": "P AE S T",
    "pasta": "P AA S T AH",
    "paste": "P EY S T",
    "patch": "P AE CH",
    "path": "P AE TH",
    "pause": "P AO Z",
    "pay": "P EY",
    "pdf": "P IY D IY EH F",
    "peach": "P IY CH",
    "peak": "P IY K",
    "pear": "P EH R",
    "pearl": "P ER L",
    "pebble": "P EH B AH L",
    "pebbles": "P EH B AH L Z",
    "pencil": "P EH N S AH L",
    "penny": "P EH N IY",
    "people": "P IY P AH L",
    "pepper": "P EH P ER",
    "percent": "P ER S EH N T",
    "perfect": "P ER F IH K T",
    "perhaps": "P ER HH AE P S",
    "person": "P ER S AH N",
    "pet": "P EH T",
    "pewter": "P Y UW T ER",
    "pharmacy": "F AA R M AH S IY",
    "phone": "F OW N",
    "photo": "F OW T OW",
    "photos": "F OW T OW Z",
    "phrase": "F R EY Z",
    "piano": "P IY AE N OW",
    "pick": "P IH K",
    "picnic": "P IH K N IH K",
    "picture": "P IH K CH ER",
    "pictures": "P IH K CH ER Z",
    "pie": "P AY",
    "piece": "P IY S",
    "pillow": "P IH L OW",
    "pilot": "P AY L AH T",
    "pin": "P IH N",
    "pine": "P AY N",
    "pink": "P IH NG K",
    "pipe": "P AY P",
    "pizza": "P IY T S AH",
    "pizzas": "P IY T S AH Z",
    "place": "P L EY S",
    "places": "P L EY S AH Z",
    "plain": "P L EY N",
    "plan": "P L AE N",
    "plane": "P L EY N",
    "planned": "P L AE N D",
    "plant": "P L AE N T",
    "plants": "P L AE N T S",
    "plate": "P L EY T",
    "play": "P L EY",
    "playlist": "P L EY L IH S T",
    "please": "P L IY Z",
    "pleasure": "P L EH ZH ER",
    "plenty": "P L EH N T IY",
    "plum": "P L AH M",
    "plums": "P L AH M Z",
    "plush": "P L AH SH",
    "pocket": "P AA K AH T",
    "podcast": "P AA D K AE S T",
    "poem": "P OW AH M",
    "point": "P OY N T",
    "points": "P OY N T S",
    "polite": "P AH L AY T",
    "pond": "P AA N D",
    "pool": "P UW L",
    "porch": "P AO R CH",
    "port": "P AO R T",
    "post": "P OW S T",
    "pot": "P AA T",
    "pouch": "P AW CH",
    "pound": "P AW N D",
    "pour": "P AO R",
    "power": "P AW ER",
    "praise": "P R EY Z",
    "presentation": "P R EH Z AH N T EY SH AH N",
    "pretty": "P R IH T IY",
    "previous": "P R IY V IY AH S",
    "price": "P R AY S",
    "pride": "P R AY D",
    "print": "P R IH N T",
    "printer": "P R IH N T ER",
    "prints": "P R IH N T S",
    "prize": "P R AY Z",
    "professional": "P R AH F EH SH AH N AH L",
    "program": "P R OW G R AE M",
    "project": "P R AA JH EH K T",
    "projects": "P R AA JH EH K T S",
    "proud": "P R AW D",
    "public": "P AH B L IH K",
    "pudding": "P UH D IH NG",
    "pull": "P UH L",
    "pure": "P Y UH R",
    "purple": "P ER P AH L",
    "push": "P UH SH",
    "put": "P UH T",
    "puzzle": "P AH Z AH L",
    "py": "P AY",
    "python": "P AY TH AA N",
    # Q
    "quack": "K W AE K",
    "quaint": "K W EY N T",
    "quartz": "K W AO R T S",
    "queen": "K W IY N",
    "quick": "K W IH K",
    "quickly": "K W IH K L IY",
    "quiet": "K W AY AH T",
    "quieter": "K W AY AH T ER",
    "quietly": "K W AY AH T L IY",
    "quilt": "K W IH L T",
    "quit": "K W IH T",
    "quite": "K W AY T",
    # R
    "rabbit": "R AE B AH T",
    "rails": "R EY L Z",
    "reefs": "R IY F S",
    "ribbons": "R IH B AH N Z",
    "robins": "R AA B AH N Z",
    "rocky": "R AA K IY",
    "rolls": "R OW L Z",
    "rose": "R OW Z",
    "rubber": "R AH B ER",
    "rumbled": "R AH M B AH L D",
    "rustled": "R AH S AH L D",
    "race": "R EY S",
    "radio": "R EY D IY OW",
    "rain": "R EY N",
    "rainbow": "R EY N B OW",
    "rainy": "R EY N IY",
    "raise": "R EY Z",
    "ran": "R AE N",
    "ranch": "R AE N CH",
    "rare": "R EH R",
    "rather": "R AE DH ER",
    "raw": "R AO",
    "reach": "R IY CH",
    "read": "R IY D",
    "readme": "R IY D M IY",
    "ready": "R EH D IY",
    "real": "R IY L",
    "receipt": "R IH S IY T",
    "recent": "R IY S AH N T",
    "recipe": "R EH S AH P IY",
    "recurring": "R IH K ER IH NG",
    "red": "R EH D",
    "redo": "R IY D UW",
    "reef": "R IY F",
    "refresh": "R IH F R EH SH",
    "relax": "R IH L AE K S",
    "relaxing": "R IH L AE K S IH NG",
    "released": "R IY L IY S T",
    "reload": "R IY L OW D",
    "remind": "R IY M AY N D",
    "reminder": "R IY M AY N D ER",
    "remote": "R IH M OW T",
    "rename": "R IY N EY M",
    "renew": "R IH N UW",
    "repair": "R IH P EH R",
    "reply": "R IH P L AY",
    "report": "R IH P AO R T",
    "reports": "R IH P AO R T S",
    "repository": "R IH P AA Z AH T AO R IY",
    "requests": "R IH K W EH S T S",
    "reschedule": "R IY S K EH JH UW L",
    "rest": "R EH S T",
    "restart": "R IY S T AA R T",
    "restaurant": "R EH S T ER AA N T",
    "restaurants": "R EH S T ER AA N T S",
    "results": "R IH Z AH L T S",
    "returns": "R IH T ER N Z",
    "review": "R IH V Y UW",
    "rewrite": "R IY R AY T",
    "rhythm": "R IH DH AH M",
    "ribbon": "R IH B AH N",
    "rice": "R AY S",
    "rich": "R IH CH",
    "ride": "R AY D",
    "ridge": "R IH JH",
    "right": "R AY T",
    "ring": "R IH NG",
    "rinse": "R IH N S",
    "ripe": "R AY P",
    "rise": "R AY Z",
    "river": "R IH V ER",
    "rivers": "R IH V ER Z",
    "road": "R OW D",
    "roast": "R OW S T",
    "robe": "R OW B",
    "robin": "R AA B AH N",
    "rock": "R AA K",
    "rocks": "R AA K S",
    "roof": "R UW F",
    "room": "R UW M",
    "roommate": "R UW M M EY T",
    "root": "R UW T",
    "rope": "R OW P",
    "rough": "R AH F",
    "round": "R AW N D",
    "route": "R AW T",
    "row": "R OW",
    "royal": "R OY AH L",
    "ruby": "R UW B IY",
    "rug": "R AH G",
    "run": "R AH N",
    "running": "R AH N IH NG",
    "rush": "R AH SH",
    "rust": "R AH S T",
    # S
    "safari": "S AH F AA R IY",
    "sailboat": "S EY L B OW T",
    "sailed": "S EY L D",
    "sat": "S AE T",
    "scent": "S EH N T",
    "scuttled": "S K AH T AH L D",
    "seas": "S IY Z",
    "shaped": "SH EY P T",
    "shawls": "SH AO L Z",
    "shone": "SH OW N",
    "showed": "SH OW D",
    "sketched": "S K EH CH T",
    "skies": "S K AY Z",
    "slipped": "S L IH P T",
    "smells": "S M EH L Z",
    "smoothly": "S M UW DH L IY",
    "soared": "S AO R D",
    "solved": "S AA L V D",
    "soothed": "S UW DH D",
    "sore": "S AO R",
    "sparks": "S P AA R K S",
    "sparrows": "S P EH R OW Z",
    "splashed": "S P L AE SH T",
    "spotted": "S P AA T AH D",
    "stacks": "S T AE K S",
    "stall": "S T AO L",
    "starry": "S T AA R IY",
    "stayed": "S T EY D",
    "strawberries": "S T R AO B EH R IY Z",
    "stripes": "S T R AY P S",
    "sturdy": "S T ER D IY",
    "sunshine": "S AH N SH AY N",
    "swam": "S W AE M",
    "swayed": "S W EY D",
    "swimming": "S W IH M IH NG",
    "safe": "S EY F",
    "sail": "S EY L",
    "salad": "S AE L AH D",
    "salt": "S AO L T",
    "sam": "S AE M",
    "same": "S EY M",
    "san": "S AE N",
    "sand": "S AE N D",
    "sandy": "S AE N D IY",
    "saturday": "S AE T ER D EY",
    "sauce": "S AO S",
    "save": "S EY V",
    "saved": "S EY V D",
    "saver": "S EY V ER",
    "saw": "S AO",
    "say": "S EY",
    "saying": "S EY IH NG",
    "scarf": "S K AA R F",
    "schedule": "S K EH JH UW L",
    "school": "S K UW L",
    "scoop": "S K UW P",
    "score": "S K AO R",
    "screen": "S K R IY N",
    "screenshot": "S K R IY N SH AA T",
    "scroll": "S K R OW L",
    "sea": "S IY",
    "search": "S ER CH",
    "season": "S IY Z AH N",
    "seat": "S IY T",
    "seating": "S IY T IH NG",
    "seattle": "S IY AE T AH L",
    "second": "S EH K AH N D",
    "see": "S IY",
    "seed": "S IY D",
    "seeds": "S IY D Z",
    "seem": "S IY M",
    "select": "S AH L EH K T",
    "send": "S EH N D",
    "sentence": "S EH N T AH N S",
    "sentences": "S EH N T AH N S AH Z",
    "serendipity": "S EH R AH N D IH P AH T IY",
    "serve": "S ER V",
    "server": "S ER V ER",
    "set": "S EH T",
    "settings": "S EH T IH NG Z",
    "seven": "S EH V AH N",
    "seventy": "S EH V AH N T IY",
    "several": "S EH V ER AH L",
    "shade": "SH EY D",
    "shadow": "SH AE D OW",
    "shake": "SH EY K",
    "shallow": "SH AE L OW",
    "shape": "SH EY P",
    "share": "SH EH R",
    "shared": "SH EH R D",
    "shark": "SH AA R K",
    "sharp": "SH AA R P",
    "shawl": "SH AO L",
    "she": "SH IY",
    "shed": "SH EH D",
    "sheep": "SH IY P",
    "sheet": "SH IY T",
    "shelf": "SH EH L F",
    "shell": "SH EH L",
    "shells": "SH EH L Z",
    "shift": "SH IH F T",
    "shine": "SH AY N",
    "shines": "SH AY N Z",
    "shiny": "SH AY N IY",
    "ship": "SH IH P",
    "shipped": "SH IH P T",
    "shirt": "SH ER T",
    "shoe": "SH UW",
    "shoes": "SH UW Z",
    "shop": "SH AA P",
    "shopping": "SH AA P IH NG",
    "shore": "SH AO R",
    "short": "SH AO R T",
    "shorter": "SH AO R T ER",
    "should": "SH UH D",
    "shout": "SH AW T",
    "shovel": "SH AH V AH L",
    "show": "SH OW",
    "shower": "SH AW ER",
    "shows": "SH OW Z",
    "shuffle": "SH AH F AH L",
    "shut": "SH AH T",
    "shy": "SH AY",
    "sick": "S IH K",
    "side": "S AY D",
    "sigh": "S AY",
    "sight": "S AY T",
    "sign": "S AY N",
    "silence": "S AY L AH N S",
    "silent": "S AY L AH N T",
    "silk": "S IH L K",
    "silver": "S IH L V ER",
    "simple": "S IH M P AH L",
    "since": "S IH N S",
    "sing": "S IH NG",
    "sings": "S IH NG Z",
    "sink": "S IH NG K",
    "sip": "S IH P",
    "sister": "S IH S T ER",
    "sister's": "S IH S T ER Z",
    "sit": "S IH T",
    "site": "S AY T",
    "six": "S IH K S",
    "sixties": "S IH K S T IY Z",
    "sixth": "S IH K S TH",
    "sixty": "S IH K S T IY",
    "size": "S AY Z",
    "sketch": "S K EH CH",
    "ski": "S K IY",
    "skill": "S K IH L",
    "skip": "S K IH P",
    "sky": "S K AY",
    "sleep": "S L IY P",
    "sleeve": "S L IY V",
    "slice": "S L AY S",
    "slide": "S L AY D",
    "slides": "S L AY D Z",
    "slight": "S L AY T",
    "slim": "S L IH M",
    "slip": "S L IH P",
    "slope": "S L OW P",
    "slow": "S L OW",
    "slowly": "S L OW L IY",
    "small": "S M AO L",
    "smart": "S M AA R T",
    "smell": "S M EH L",
    "smile": "S M AY L",
    "smoke": "S M OW K",
    "smooth": "S M UW DH",
    "snack": "S N AE K",
    "snacks": "S N AE K S",
    "snail": "S N EY L",
    "snow": "S N OW",
    "snowy": "S N OW IY",
    "so": "S OW",
    "soap": "S OW P",
    "soar": "S AO R",
    "socks": "S AA K S",
    "sofa": "S OW F AH",
    "soft": "S AO F T",
    "softly": "S AO F T L IY",
    "soil": "S OY L",
    "solar": "S OW L ER",
    "solid": "S AA L AH D",
    "solve": "S AA L V",
    "some": "S AH M",
    "something": "S AH M TH IH NG",
    "song": "S AO NG",
    "songs": "S AO NG Z",
    "soon": "S UW N",
    "soothe": "S UW DH",
    "sort": "S AO R T",
    "sound": "S AW N D",
    "sounds": "S AW N D Z",
    "soup": "S UW P",
    "sour": "S AW ER",
    "south": "S AW TH",
    "space": "S P EY S",
    "spanish": "S P AE N IH SH",
    "spark": "S P AA R K",
    "sparkled": "S P AA R K AH L D",
    "sparrow": "S P EH R OW",
    "speak": "S P IY K",
    "speaker": "S P IY K ER",
    "special": "S P EH SH AH L",
    "speed": "S P IY D",
    "spell": "S P EH L",
    "spelling": "S P EH L IH NG",
    "spend": "S P EH N D",
    "spending": "S P EH N D IH NG",
    "sphere": "S F IH R",
    "spice": "S P AY S",
    "spicy": "S P AY S IY",
    "spider": "S P AY D ER",
    "spin": "S P IH N",
    "splash": "S P L AE SH",
    "sponge": "S P AH N JH",
    "spoon": "S P UW N",
    "sport": "S P AO R T",
    "spot": "S P AA T",
    "spray": "S P R EY",
    "spread": "S P R EH D",
    "spreadsheet": "S P R EH D SH IY T",
    "spring": "S P R IH NG",
    "sprout": "S P R AW T",
    "square": "S K W EH R",
    "squash": "S K W AA SH",
    "squeeze": "S K W IY Z",
    "squid": "S K W IH D",
    "squirrel": "S K W ER AH L",
    "stadium": "S T EY D IY AH M",
    "stage": "S T EY JH",
    "stairs": "S T EH R Z",
    "stamp": "S T AE M P",
    "stand": "S T AE N D",
    "star": "S T AA R",
    "stars": "S T AA R Z",
    "start": "S T AA R T",
    "starts": "S T AA R T S",
    "station": "S T EY SH AH N",
    "statue": "S T AE CH UW",
    "stay": "S T EY",
    "stays": "S T EY Z",
    "steady": "S T EH D IY",
    "steam": "S T IY M",
    "steel": "S T IY L",
    "steep": "S T IY P",
    "step": "S T EH P",
    "stew": "S T UW",
    "stick": "S T IH K",
    "still": "S T IH L",
    "stir": "S T ER",
    "stitch": "S T IH CH",
    "stone": "S T OW N",
    "stones": "S T OW N Z",
    "stood": "S T UH D",
    "stool": "S T UW L",
    "stop": "S T AA P",
    "stopped": "S T AA P T",
    "storage": "S T AO R AH JH",
    "store": "S T AO R",
    "storm": "S T AO R M",
    "story": "S T AO R IY",
    "stove": "S T OW V",
    "straight": "S T R EY T",
    "strange": "S T R EY N JH",
    "straw": "S T R AO",
    "stream": "S T R IY M",
    "street": "S T R IY T",
    "stretch": "S T R EH CH",
    "strict": "S T R IH K T",
    "string": "S T R IH NG",
    "stripe": "S T R AY P",
    "stroll": "S T R OW L",
    "strong": "S T R AO NG",
    "student": "S T UW D AH N T",
    "students": "S T UW D AH N T S",
    "studio": "S T UW D IY OW",
    "study": "S T AH D IY",
    "studying": "S T AH D IY IH NG",
    "stuff": "S T AH F",
    "style": "S T AY L",
    "subtle": "S AH T AH L",
    "such": "S AH CH",
    "sudden": "S AH D AH N",
    "sugar": "SH UH G ER",
    "suggest": "S AH G JH EH S T",
    "suit": "S UW T",
    "sum": "S AH M",
    "summarize": "S AH M ER AY Z",
    "summer": "S AH M ER",
    "sun": "S AH N",
    "sunday": "S AH N D EY",
    "sunny": "S AH N IY",
    "sunrise": "S AH N R AY Z",
    "sunset": "S AH N S EH T",
    "super": "S UW P ER",
    "sure": "SH UH R",
    "surf": "S ER F",
    "swan": "S W AA N",
    "swap": "S W AA P",
    "sway": "S W EY",
    "sweater": "S W EH T ER",
    "sweep": "S W IY P",
    "sweet": "S W IY T",
    "swift": "S W IH F T",
    "swim": "S W IH M",
    "swing": "S W IH NG",
    "swirl": "S W ER L",
    "switch": "S W IH CH",
    "sword": "S AO R D",
    "syrup": "S ER AH P",
    "system": "S IH S T AH M",
    # T
    "tab": "T AE B",
    "tarts": "T AA R T S",
    "thrived": "TH R AY V D",
    "thumbs": "TH AH M Z",
    "tied": "T AY D",
    "toasted": "T OW S T AH D",
    "tortoise": "T AO R T AH S",
    "toward": "T AH W AO R D",
    "trees": "T R IY Z",
    "trellis": "T R EH L AH S",
    "tuned": "T UW N D",
    "table": "T EY B AH L",
    "tail": "T EY L",
    "take": "T EY K",
    "tale": "T EY L",
    "talk": "T AO K",
    "tall": "T AO L",
    "tallest": "T AO L AH S T",
    "tangerine": "T AE N JH ER IY N",
    "tap": "T AE P",
    "tape": "T EY P",
    "tart": "T AA R T",
    "task": "T AE S K",
    "taste": "T EY S T",
    "tastes": "T EY S T S",
    "tasty": "T EY S T IY",
    "taxes": "T AE K S AH Z",
    "tea": "T IY",
    "teach": "T IY CH",
    "teacher": "T IY CH ER",
    "team": "T IY M",
    "teapot": "T IY P AA T",
    "teeth": "T IY TH",
    "tell": "T EH L",
    "ten": "T EH N",
    "tennis": "T EH N AH S",
    "tent": "T EH N T",
    "terminal": "T ER M AH N AH L",
    "test": "T EH S T",
    "tests": "T EH S T S",
    "text": "T EH K S T",
    "than": "DH AE N",
    "thank": "TH AE NG K",
    "that": "DH AE T",
    "thaw": "TH AO",
    "the": "DH AH",
    "theater": "TH IY AH T ER",
    "their": "DH EH R",
    "them": "DH EH M",
    "theme": "TH IY M",
    "then": "DH EH N",
    "there": "DH EH R",
    "thermostat": "TH ER M AH S T AE T",
    "these": "DH IY Z",
    "they": "DH EY",
    "thick": "TH IH K",
    "thin": "TH IH N",
    "thing": "TH IH NG",
    "things": "TH IH NG Z",
    "think": "TH IH NG K",
    "third": "TH ER D",
    "thirst": "TH ER S T",
    "thirty": "TH ER T IY",
    "this": "DH IH S",
    "thorn": "TH AO R N",
    "those": "DH OW Z",
    "though": "DH OW",
    "thought": "TH AO T",
    "thousand": "TH AW Z AH N D",
    "thread": "TH R EH D",
    "three": "TH R IY",
    "threw": "TH R UW",
    "thrive": "TH R AY V",
    "throat": "TH R OW T",
    "through": "TH R UW",
    "throw": "TH R OW",
    "thumb": "TH AH M",
    "thunder": "TH AH N D ER",
    "thursday": "TH ER Z D EY",
    "thyme": "T AY M",
    "ticket": "T IH K AH T",
    "tickets": "T IH K AH T S",
    "tide": "T AY D",
    "tidy": "T AY D IY",
    "tie": "T AY",
    "tiger": "T AY G ER",
    "tight": "T AY T",
    "tile": "T AY L",
    "till": "T IH L",
    "timber": "T IH M B ER",
    "time": "T AY M",
    "timer": "T AY M ER",
    "times": "T AY M Z",
    "tiny": "T AY N IY",
    "tip": "T IH P",
    "tips": "T IH P S",
    "tire": "T AY ER",
    "title": "T AY T AH L",
    "titles": "T AY T AH L Z",
    "to": "T UW",
    "toast": "T OW S T",
    "today": "T AH D EY",
    "together": "T AH G EH DH ER",
    "told": "T OW L D",
    "tom": "T AA M",
    "tomato": "T AH M EY T OW",
    "tomatoes": "T AH M EY T OW Z",
    "tomorrow": "T AH M AA R OW",
    "tone": "T OW N",
    "tonight": "T AH N AY T",
    "too": "T UW",
    "took": "T UH K",
    "tool": "T UW L",
    "tools": "T UW L Z",
    "tooth": "T UW TH",
    "top": "T AA P",
    "torch": "T AO R CH",
    "total": "T OW T AH L",
    "touch": "T AH CH",
    "tough": "T AH F",
    "tour": "T UH R",
    "towel": "T AW AH L",
    "tower": "T AW ER",
    "town": "T AW N",
    "toy": "T OY",
    "toys": "T OY Z",
    "track": "T R AE K",
    "trail": "T R EY L",
    "train": "T R EY N",
    "translate": "T R AE N Z L EY T",
    "trash": "T R AE SH",
    "travel": "T R AE V AH L",
    "tray": "T R EY",
    "treasure": "T R EH ZH ER",
    "tree": "T R IY",
    "trip": "T R IH P",
    "trophy": "T R OW F IY",
    "trout": "T R AW T",
    "truck": "T R AH K",
    "true": "T R UW",
    "trunk": "T R AH NG K",
    "trust": "T R AH S T",
    "truth": "T R UW TH",
    "try": "T R AY",
    "trying": "T R AY IH NG",
    "tuesday": "T UW Z D EY",
    "tulip": "T UW L IH P",
    "tulips": "T UW L IH P S",
    "tune": "T UW N",
    "tunnel": "T AH N AH L",
    "turn": "T ER N",
    "turtle": "T ER T AH L",
    "tutorial": "T UW T AO R IY AH L",
    "tv": "T IY V IY",
    "twelve": "T W EH L V",
    "twenty": "T W EH N T IY",
    "twice": "T W AY S",
    "twig": "T W IH G",
    "twilight": "T W AY L AY T",
    "twin": "T W IH N",
    "twinkle": "T W IH NG K AH L",
    "twist": "T W IH S T",
    "two": "T UW",
    "type": "T AY P",
    "typing": "T AY P IH NG",
    # U
    "umbrella": "AH M B R EH L AH",
    "under": "AH N D ER",
    "undo": "AH N D UW",
    "union": "Y UW N Y AH N",
    "unique": "Y UW N IY K",
    "unit": "Y UW N AH T",
    "unlock": "AH N L AA K",
    "until": "AH N T IH L",
    "up": "AH P",
    "upbeat": "AH P B IY T",
    "us": "AH S",
    "update": "AH P D EY T",
    "upon": "AH P AA N",
    "use": "Y UW Z",
    "used": "Y UW Z D",
    "useful": "Y UW S F AH L",
    "using": "Y UW Z IH NG",
    "usual": "Y UW ZH UW AH L",
    "usually": "Y UW ZH UW AH L IY",
    # V
    "vacation": "V EY K EY SH AH N",
    "vases": "V EY S AH Z",
    "vessels": "V EH S AH L Z",
    "vintage": "V IH N T AH JH",
    "valley": "V AE L IY",
    "value": "V AE L Y UW",
    "van": "V AE N",
    "vanilla": "V AH N IH L AH",
    "variable": "V EH R IY AH B AH L",
    "vase": "V EY S",
    "vast": "V AE S T",
    "vault": "V AO L T",
    "velvet": "V EH L V AH T",
    "venue": "V EH N Y UW",
    "verse": "V ER S",
    "version": "V ER ZH AH N",
    "very": "V EH R IY",
    "vessel": "V EH S AH L",
    "vest": "V EH S T",
    "video": "V IH D IY OW",
    "view": "V Y UW",
    "views": "V Y UW Z",
    "village": "V IH L AH JH",
    "vine": "V AY N",
    "vines": "V AY N Z",
    "violet": "V AY AH L AH T",
    "violin": "V AY AH L IH N",
    "virtual": "V ER CH UW AH L",
    "vision": "V IH ZH AH N",
    "visit": "V IH Z AH T",
    "vivid": "V IH V AH D",
    "voice": "V OY S",
    "voices": "V OY S AH Z",
    "volume": "V AA L Y UW M",
    "vote": "V OW T",
    "voyage": "V OY AH JH",
    # W
    "waffle": "W AA F AH L",
    "waffles": "W AA F AH L Z",
    "walnuts": "W AO L N AH T S",
    "washed": "W AA SH T",
    "watched": "W AA CH T",
    "waterfall": "W AO T ER F AO L",
    "weaves": "W IY V Z",
    "whales": "W EY L Z",
    "winding": "W AY N D IH NG",
    "winds": "W AY N D Z",
    "wonderful": "W AH N D ER F AH L",
    "wore": "W AO R",
    "wagon": "W AE G AH N",
    "wait": "W EY T",
    "wake": "W EY K",
    "walk": "W AO K",
    "walker": "W AO K ER",
    "walking": "W AO K IH NG",
    "wall": "W AO L",
    "wallet": "W AA L AH T",
    "wallpaper": "W AO L P EY P ER",
    "walnut": "W AO L N AH T",
    "want": "W AA N T",
    "wants": "W AA N T S",
    "warm": "W AO R M",
    "warmth": "W AO R M TH",
    "was": "W AA Z",
    "wash": "W AA SH",
    "wasp": "W AA S P",
    "watch": "W AA CH",
    "water": "W AO T ER",
    "wave": "W EY V",
    "waves": "W EY V Z",
    "wax": "W AE K S",
    "way": "W EY",
    "we": "W IY",
    "wealth": "W EH L TH",
    "wear": "W EH R",
    "weather": "W EH DH ER",
    "weave": "W IY V",
    "web": "W EH B",
    "wedding": "W EH D IH NG",
    "wedge": "W EH JH",
    "wednesday": "W EH N Z D EY",
    "week": "W IY K",
    "weekend": "W IY K EH N D",
    "weekly": "W IY K L IY",
    "weigh": "W EY",
    "weight": "W EY T",
    "welcome": "W EH L K AH M",
    "well": "W EH L",
    "went": "W EH N T",
    "were": "W ER",
    "west": "W EH S T",
    "wet": "W EH T",
    "whale": "W EY L",
    "what": "W AH T",
    "wheat": "W IY T",
    "wheel": "W IY L",
    "when": "W EH N",
    "where": "W EH R",
    "whether": "W EH DH ER",
    "which": "W IH CH",
    "while": "W AY L",
    "whip": "W IH P",
    "whirl": "W ER L",
    "whisper": "W IH S P ER",
    "whistle": "W IH S AH L",
    "white": "W AY T",
    "who": "HH UW",
    "whole": "HH OW L",
    "whom": "HH UW M",
    "whose": "HH UW Z",
    "why": "W AY",
    "wide": "W AY D",
    "wife": "W AY F",
    "wifi": "W AY F AY",
    "wikipedia": "W IH K AH P IY D IY AH",
    "wild": "W AY L D",
    "will": "W IH L",
    "willow": "W IH L OW",
    "win": "W IH N",
    "wind": "W IH N D",
    "window": "W IH N D OW",
    "windy": "W IH N D IY",
    "wine": "W AY N",
    "wing": "W IH NG",
    "wings": "W IH NG Z",
    "winter": "W IH N T ER",
    "wipe": "W AY P",
    "wire": "W AY ER",
    "wise": "W AY Z",
    "wish": "W IH SH",
    "with": "W IH DH",
    "woke": "W OW K",
    "wolf": "W UH L F",
    "woman": "W UH M AH N",
    "won": "W AH N",
    "wonder": "W AH N D ER",
    "wood": "W UH D",
    "wooden": "W UH D AH N",
    "woods": "W UH D Z",
    "wool": "W UH L",
    "word": "W ER D",
    "words": "W ER D Z",
    "work": "W ER K",
    "working": "W ER K IH NG",
    "workout": "W ER K AW T",
    "world": "W ER L D",
    "worm": "W ER M",
    "worry": "W ER IY",
    "worth": "W ER TH",
    "would": "W UH D",
    "woven": "W OW V AH N",
    "wrap": "R AE P",
    "wreath": "R IY TH",
    "wrist": "R IH S T",
    "write": "R AY T",
    "writing": "R AY T IH NG",
    "wrong": "R AO NG",
    "wrote": "R OW T",
    # Y
    "yacht": "Y AA T",
    "yard": "Y AA R D",
    "yarn": "Y AA R N",
    "yawn": "Y AO N",
    "year": "Y IH R",
    "years": "Y IH R Z",
    "yeast": "Y IY S T",
    "yell": "Y EH L",
    "yellow": "Y EH L OW",
    "yes": "Y EH S",
    "yesterday": "Y EH S T ER D EY",
    "yet": "Y EH T",
    "yield": "Y IY L D",
    "yoga": "Y OW G AH",
    "yogurt": "Y OW G ER T",
    "yolk": "Y OW K",
    "york": "Y AO R K",
    "you": "Y UW",
    "young": "Y AH NG",
    "your": "Y UH R",
    "yours": "Y UH R Z",
    "youth": "Y UW TH",
    "youtube": "Y UW T UW B",
    "yule": "Y UW L",
    # Z
    "zebra": "Z IY B R AH",
    "zero": "Z IH R OW",
    "zest": "Z EH S T",
    "zigzag": "Z IH G Z AE G",
    "zinc": "Z IH NG K",
    "zip": "Z IH P",
    "zipper": "Z IH P ER",
    "zone": "Z OW N",
    "zoo": "Z UW",
    "zoom": "Z UW M",
}

LEXICON: dict[str, tuple[str, ...]] = {
    w: tuple(p.split()) for w, p in _RAW_LEXICON.items()
}

for _w, _phones in LEXICON.items():
    for _p in _phones:
        if _p not in PHONEME_SET:
            raise ValueError(f"Invalid phoneme {_p!r} in LEXICON[{_w!r}]")


_SIBILANTS = frozenset({"S", "Z", "SH", "ZH", "CH", "JH"})
_VOICELESS = frozenset({"P", "T", "K", "F", "TH"})
_ALVEOLAR_STOPS = frozenset({"T", "D"})


def _append_s(phones: list[str]) -> list[str]:
    if not phones:
        return ["S"]
    last = phones[-1]
    if last in _SIBILANTS:
        return phones + ["IH", "Z"]
    if last in _VOICELESS:
        return phones + ["S"]
    return phones + ["Z"]


def _append_ed(phones: list[str]) -> list[str]:
    if not phones:
        return ["D"]
    last = phones[-1]
    if last in _ALVEOLAR_STOPS:
        return phones + ["IH", "D"]
    if last in _VOICELESS or last in ("SH", "CH", "S"):
        return phones + ["T"]
    return phones + ["D"]


def _lookup_morphological(word: str) -> tuple[str, ...] | None:
    """Try exact lexicon lookup, then inflected forms (-'s, -s/-es, -ed, -ing, -er, -est, -ly)."""
    if word in LEXICON:
        return LEXICON[word]

    if word.endswith("'s") and len(word) > 2:
        stem = word[:-2]
        if stem in LEXICON:
            return tuple(_append_s(list(LEXICON[stem])))

    clean = word.replace("'", "")
    if clean in LEXICON:
        return LEXICON[clean]

    if clean.endswith("ies") and len(clean) > 4:
        stem = clean[:-3] + "y"
        if stem in LEXICON:
            return tuple(_append_s(list(LEXICON[stem])))
    if clean.endswith("es") and len(clean) > 3:
        for stem in (clean[:-2], clean[:-1]):
            if stem in LEXICON:
                return tuple(_append_s(list(LEXICON[stem])))
    if clean.endswith("s") and len(clean) > 2:
        stem = clean[:-1]
        if stem in LEXICON:
            return tuple(_append_s(list(LEXICON[stem])))

    if clean.endswith("ied") and len(clean) > 4:
        stem = clean[:-3] + "y"
        if stem in LEXICON:
            return tuple(_append_ed(list(LEXICON[stem])))
    if clean.endswith("ed") and len(clean) > 3:
        candidates = [clean[:-2], clean[:-1]]
        if len(clean) > 4 and clean[-3] == clean[-4]:
            candidates.append(clean[:-3])
        for stem in candidates:
            if stem in LEXICON:
                return tuple(_append_ed(list(LEXICON[stem])))

    if clean.endswith("ing") and len(clean) > 4:
        candidates = [clean[:-3], clean[:-3] + "e"]
        if len(clean) > 5 and clean[-4] == clean[-5]:
            candidates.append(clean[:-4])
        for stem in candidates:
            if stem in LEXICON:
                return LEXICON[stem] + ("IH", "NG")

    if clean.endswith("er") and len(clean) > 3:
        candidates = [clean[:-2], clean[:-1]]
        if len(clean) > 4 and clean[-3] == clean[-4]:
            candidates.append(clean[:-3])
        for stem in candidates:
            if stem in LEXICON:
                return LEXICON[stem] + ("ER",)
    if clean.endswith("est") and len(clean) > 4:
        candidates = [clean[:-3], clean[:-2]]
        if len(clean) > 5 and clean[-4] == clean[-5]:
            candidates.append(clean[:-4])
        for stem in candidates:
            if stem in LEXICON:
                return LEXICON[stem] + ("AH", "S", "T")
    if clean.endswith("ly") and len(clean) > 3:
        stem = clean[:-2]
        if stem in LEXICON:
            return LEXICON[stem] + ("L", "IY")

    return None


_VOWELS = frozenset("aeiouy")
_SOFT_NEXT = frozenset("eiy")


def _rule_g2p(word: str) -> tuple[str, ...]:
    """Deterministic English letter-to-sound fallback returning 39-ARPAbet phonemes."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ()

    phones: list[str] = []
    n = len(w)
    i = 0

    has_silent_e = (
        n >= 3
        and w[-1] == "e"
        and w[-2] not in _VOWELS
        and w[-2:] != "le"
        and any(c in _VOWELS for c in w[:-1])
    )
    end_limit = n - 1 if has_silent_e else n

    while i < end_limit:
        rem = w[i:end_limit]
        full_rem = w[i:]

        if full_rem == "tion":
            phones.extend(["SH", "AH", "N"])
            break
        if full_rem == "sion":
            prev_is_vowel = i > 0 and w[i - 1] in _VOWELS
            phones.extend(["ZH" if prev_is_vowel else "SH", "AH", "N"])
            break
        if full_rem == "ture":
            phones.extend(["CH", "ER"])
            break
        if full_rem == "sure":
            phones.extend(["ZH", "ER"])
            break
        if full_rem == "le" and i > 0 and w[i - 1] not in _VOWELS:
            phones.extend(["AH", "L"])
            break

        if rem.startswith("igh"):
            phones.append("AY")
            i += 3
            continue
        if rem.startswith("tch"):
            phones.append("CH")
            i += 3
            continue
        if rem.startswith("dge"):
            phones.append("JH")
            i += 3
            continue
        if rem.startswith("sch"):
            phones.extend(["S", "K"])
            i += 3
            continue

        if i == 0 and rem.startswith("kn"):
            phones.append("N")
            i += 2
            continue
        if i == 0 and rem.startswith("wr"):
            phones.append("R")
            i += 2
            continue
        if rem.startswith("ph"):
            phones.append("F")
            i += 2
            continue
        if rem.startswith("sh"):
            phones.append("SH")
            i += 2
            continue
        if rem.startswith("ch"):
            phones.append("CH")
            i += 2
            continue
        if rem.startswith("th"):
            phones.append("DH" if i == 0 and w.startswith(("th",)) and len(w) <= 4 else "TH")
            i += 2
            continue
        if rem.startswith("wh"):
            phones.append("W")
            i += 2
            continue
        if rem.startswith("qu"):
            phones.extend(["K", "W"])
            i += 2
            continue
        if rem.startswith("ck"):
            phones.append("K")
            i += 2
            continue
        if rem.startswith("ng"):
            phones.append("NG")
            i += 2
            continue
        if rem.startswith("nk"):
            phones.extend(["NG", "K"])
            i += 2
            continue
        if rem.startswith("gh"):
            if i == 0:
                phones.append("G")
            i += 2
            continue
        if rem.startswith("mb") and i + 2 == end_limit:
            phones.append("M")
            i += 2
            continue

        if has_silent_e and i + 2 == end_limit and w[i + 1] == "r":
            if w[i] == "i":
                phones.extend(["AY", "ER"])
                i += 2
                continue
            if w[i] == "a":
                phones.extend(["EH", "R"])
                i += 2
                continue
            if w[i] == "o":
                phones.extend(["AO", "R"])
                i += 2
                continue
            if w[i] == "u":
                phones.extend(["UH", "R"])
                i += 2
                continue

        if rem.startswith(("ee", "ea")):
            phones.append("IY")
            i += 2
            continue
        if rem.startswith("oo"):
            phones.append("UW")
            i += 2
            continue
        if rem.startswith(("ou", "ow")):
            phones.append("AW" if i + 2 < end_limit else "OW")
            i += 2
            continue
        if rem.startswith(("oi", "oy")):
            phones.append("OY")
            i += 2
            continue
        if rem.startswith(("ai", "ay")):
            phones.append("EY")
            i += 2
            continue
        if rem.startswith(("au", "aw")):
            phones.append("AO")
            i += 2
            continue
        if rem.startswith(("oa", "oe")):
            phones.append("OW")
            i += 2
            continue
        if rem.startswith("ie"):
            phones.append("IY")
            i += 2
            continue
        if rem.startswith(("ew", "ue", "ui")):
            phones.append("UW")
            i += 2
            continue
        if rem.startswith(("er", "ir", "ur")):
            phones.append("ER")
            i += 2
            continue
        if rem.startswith("ar"):
            phones.extend(["AA", "R"])
            i += 2
            continue
        if rem.startswith("or"):
            phones.extend(["AO", "R"])
            i += 2
            continue

        ch = w[i]
        nxt = w[i + 1] if i + 1 < n else ""

        if ch not in _VOWELS and ch == nxt:
            i += 1
            continue

        if ch in "aeiouy":
            is_long = has_silent_e and i == end_limit - 2
            if ch == "a":
                phones.append("EY" if is_long else "AE")
            elif ch == "e":
                phones.append("IY" if is_long else "EH")
            elif ch == "i":
                phones.append("AY" if is_long else "IH")
            elif ch == "o":
                phones.append("OW" if is_long else "AA")
            elif ch == "u":
                phones.append("UW" if is_long else "AH")
            elif ch == "y":
                if i == 0:
                    phones.append("Y")
                elif i == end_limit - 1:
                    phones.append("IY" if n > 3 else "AY")
                else:
                    phones.append("IH")
            i += 1
            continue

        if ch == "c":
            phones.append("S" if nxt in _SOFT_NEXT else "K")
        elif ch == "g":
            phones.append("JH" if nxt in _SOFT_NEXT else "G")
        elif ch == "x":
            phones.extend(["K", "S"])
        elif ch == "h":
            phones.append("HH")
        elif ch == "j":
            phones.append("JH")
        elif ch == "q":
            phones.append("K")
        else:
            single_map = {
                "b": "B", "d": "D", "f": "F", "k": "K", "l": "L",
                "m": "M", "n": "N", "p": "P", "r": "R", "s": "S",
                "t": "T", "v": "V", "w": "W", "z": "Z",
            }
            if ch in single_map:
                phones.append(single_map[ch])
        i += 1

    return tuple(phones)


def tokenize_words(phrase: str) -> list[str]:
    """Match Silent Dive's `score.words` tokenization rule."""
    return re.sub(r"[^a-z0-9' ]", " ", phrase.lower()).split()


def word_to_phonemes(word: str) -> tuple[str, ...]:
    """Map an English word to stress-stripped 39-ARPAbet phonemes."""
    w = word.lower().strip()
    if not w:
        return ()
    hit = _lookup_morphological(w)
    if hit is not None:
        return hit
    return _rule_g2p(w)


def phrase_to_phonemes(phrase: str) -> list[str]:
    """Map an English phrase to its concatenated 39-ARPAbet phoneme sequence."""
    out: list[str] = []
    for w in tokenize_words(phrase):
        out.extend(word_to_phonemes(w))
    return out


def phoneme_to_viseme(phoneme: str) -> str:
    """Map a single ARPAbet phoneme (with or without stress digit) to one of 14 visemes."""
    clean = re.sub(r"[0-9]+$", "", phoneme.upper())
    return PHONEME_TO_VISEME[clean]


def phrase_to_visemes(phrase: str, *, collapse_repeats: bool = False) -> list[str]:
    """Map an English phrase to its canonical 14-class viseme sequence."""
    vis = [PHONEME_TO_VISEME[p] for p in phrase_to_phonemes(phrase)]
    if not collapse_repeats or not vis:
        return vis
    collapsed = [vis[0]]
    for v in vis[1:]:
        if v != collapsed[-1]:
            collapsed.append(v)
    return collapsed


def phrase_to_viseme_bigrams(
    phrase: str,
    *,
    collapse_repeats: bool = False,
) -> list[tuple[str, str]]:
    """Extract ordered adjacent viseme bigrams across the phrase."""
    vis = phrase_to_visemes(phrase, collapse_repeats=collapse_repeats)
    return list(zip(vis, vis[1:]))


def estimate_mouthing_seconds(phrase: str) -> float:
    """Estimate active silent mouthing duration (seconds) calibrated to Silent Dive clips."""
    n_words = len(tokenize_words(phrase))
    if n_words == 0:
        return 0.0
    return DEFAULT_BASE_SECONDS + DEFAULT_SECONDS_PER_WORD * n_words


# ---------------------------------------------------------------------------
# 3. Submodular Concave-over-Modular Selection (Wei et al., ICASSP 2014)
# ---------------------------------------------------------------------------


def _phrase_features(
    phrase: str,
    *,
    weight_viseme: float,
    weight_bigram: float,
    weight_phoneme: float,
    weight_word_div: float,
) -> dict[tuple[str, object], tuple[float, int]]:
    """Build weighted sparse feature count vector for a phrase."""
    feats: dict[tuple[str, object], tuple[float, int]] = {}
    phones = phrase_to_phonemes(phrase)
    visemes = [PHONEME_TO_VISEME[p] for p in phones]
    bigrams = list(zip(visemes, visemes[1:]))
    words = tokenize_words(phrase)

    if weight_viseme > 0.0:
        for v, c in Counter(visemes).items():
            feats[("V", v)] = (weight_viseme, c)
    if weight_bigram > 0.0:
        for bg, c in Counter(bigrams).items():
            feats[("B", bg)] = (weight_bigram, c)
    if weight_phoneme > 0.0:
        for p, c in Counter(phones).items():
            feats[("P", p)] = (weight_phoneme, c)
    if weight_word_div > 0.0:
        for w, c in Counter(words).items():
            feats[("W", w)] = (weight_word_div, c)
    return feats


def submodular_select_phrases(
    candidates: Sequence[str],
    budget_n: int,
    *,
    durations: dict[str, float] | None = None,
    weight_viseme: float = 1.0,
    weight_bigram: float = 2.0,
    weight_phoneme: float = 1.0,
    weight_word_div: float = 0.5,
) -> list[str]:
    """Select `budget_n` phrases via Concave-over-Modular greedy submodular maximization.

    Maximizes:
        F(S) = sum_u w_u * log(1 + count_S(u))
    over visemes, viseme bigrams, phonemes, and lexical words.
    When `durations` is provided, normalizes marginal gain by phrase duration
    `delta(x | S) / duration(x)` (cost-normalized greedy, Wei et al. 2014).
    """
    if budget_n <= 0 or not candidates:
        return []

    unique_candidates = list(dict.fromkeys(candidates))
    k = min(budget_n, len(unique_candidates))

    feat_list = [
        _phrase_features(
            p,
            weight_viseme=weight_viseme,
            weight_bigram=weight_bigram,
            weight_phoneme=weight_phoneme,
            weight_word_div=weight_word_div,
        )
        for p in unique_candidates
    ]

    costs: list[float] | None = None
    if durations is not None:
        costs = []
        for p in unique_candidates:
            d = durations.get(p)
            if d is None or d <= 0.0:
                d = estimate_mouthing_seconds(p)
            costs.append(max(float(d), 1e-6))

    counts: dict[tuple[str, object], int] = {}
    remaining = list(range(len(unique_candidates)))
    selected_indices: list[int] = []
    log1p = math.log1p

    for _ in range(k):
        best_idx = -1
        best_score = -1.0

        for idx in remaining:
            gain = 0.0
            for feat_key, (w, c) in feat_list[idx].items():
                cur = counts.get(feat_key, 0)
                gain += w * (log1p(cur + c) - log1p(cur))
            score = gain / costs[idx] if costs is not None else gain
            if score > best_score:
                best_score = score
                best_idx = idx

        selected_indices.append(best_idx)
        remaining.remove(best_idx)
        for feat_key, (_, c) in feat_list[best_idx].items():
            counts[feat_key] = counts.get(feat_key, 0) + c

    return [unique_candidates[i] for i in selected_indices]


# ---------------------------------------------------------------------------
# 4. Coverage Reporting
# ---------------------------------------------------------------------------


def coverage_report(selected: Sequence[str], target_phrases: Sequence[str]) -> dict:
    """Measure viseme, viseme-bigram, phoneme, word, and duration coverage.

    Returns a JSON-serializable dict with fractions, counts, and missing sets.
    """
    sel_phonemes: set[str] = set()
    sel_visemes: set[str] = set()
    sel_bigrams: set[tuple[str, str]] = set()
    sel_distinct_bigrams: set[tuple[str, str]] = set()
    total_words = 0
    total_seconds = 0.0

    for p in selected:
        phones = phrase_to_phonemes(p)
        vis = [PHONEME_TO_VISEME[ph] for ph in phones]
        sel_phonemes.update(phones)
        sel_visemes.update(vis)
        sel_bigrams.update(zip(vis, vis[1:]))
        sel_distinct_bigrams.update((a, b) for a, b in zip(vis, vis[1:]) if a != b)
        total_words += len(tokenize_words(p))
        total_seconds += estimate_mouthing_seconds(p)

    tgt_phonemes: set[str] = set()
    tgt_visemes: set[str] = set()
    tgt_bigrams: set[tuple[str, str]] = set()
    tgt_distinct_bigrams: set[tuple[str, str]] = set()

    for p in target_phrases:
        phones = phrase_to_phonemes(p)
        vis = [PHONEME_TO_VISEME[ph] for ph in phones]
        tgt_phonemes.update(phones)
        tgt_visemes.update(vis)
        tgt_bigrams.update(zip(vis, vis[1:]))
        tgt_distinct_bigrams.update((a, b) for a, b in zip(vis, vis[1:]) if a != b)

    covered_tgt_bigrams = sel_bigrams & tgt_bigrams
    covered_tgt_distinct = sel_distinct_bigrams & tgt_distinct_bigrams

    bigram_cov = len(covered_tgt_bigrams) / len(tgt_bigrams) if tgt_bigrams else 1.0
    distinct_bigram_cov = (
        len(covered_tgt_distinct) / len(tgt_distinct_bigrams) if tgt_distinct_bigrams else 1.0
    )

    return {
        "n_phrases": len(selected),
        "viseme_coverage_14": len(sel_visemes) / len(VISEMES_14),
        "visemes_covered": len(sel_visemes),
        "visemes_total": len(VISEMES_14),
        "missing_visemes": sorted(VISEME_SET - sel_visemes),
        "target_viseme_bigram_coverage": bigram_cov,
        "target_viseme_bigrams_covered": len(covered_tgt_bigrams),
        "target_viseme_bigrams_total": len(tgt_bigrams),
        "target_distinct_transition_coverage": distinct_bigram_cov,
        "selected_unique_viseme_bigrams": len(sel_bigrams),
        "phoneme_coverage_39": len(sel_phonemes) / len(PHONEMES_39),
        "phonemes_covered": len(sel_phonemes),
        "phonemes_total": len(PHONEMES_39),
        "missing_phonemes": sorted(PHONEME_SET - sel_phonemes),
        "target_phoneme_coverage": (
            len(sel_phonemes & tgt_phonemes) / len(tgt_phonemes) if tgt_phonemes else 1.0
        ),
        "total_words": total_words,
        "unique_words": len({w for p in selected for w in tokenize_words(p)}),
        "estimated_active_mouthing_seconds": round(total_seconds, 2),
    }


# ---------------------------------------------------------------------------
# 5. Universal 2-Minute Onboarding Scripts (20 & 25 sentences)
#    Selected via submodular_select_phrases over a verified natural-English
#    pool (6-9 words each, 0 near-copies with COMMANDS, ALLOWED, OFF_LIST,
#    CLASSIFIER, REQUESTS, TRAIN_REQUESTS, or each other).
#    UNIVERSAL_ONBOARDING_20 is the exact optimal greedy prefix of _25
#    (43.3s active mouthing, 14/14 visemes, 39/39 phonemes, 98.1% command
#    viseme bigrams, 95.4% request viseme bigrams).
# ---------------------------------------------------------------------------

UNIVERSAL_ONBOARDING_25: list[str] = [
    "our plush velvet cloak kept fair weather hikers warm",
    "the royal museum displayed ancient gold coins proudly",
    "we watched bright sparks rise from the campfire",
    "huge gray clouds drifted over steep rocky hills",
    "the young chef measured pure vanilla with joy",
    "five vessels sailed halfway past the safe harbor",
    "my watch stopped while walking through thick mist",
    "she enjoyed rich flavor from ripe pears by dusk",
    "my yellow kayak glides through icy blue water",
    "my garden grew extra olives beside the porch",
    "the swift stream splashed loudly over smooth boulders",
    "their usual sunday walk followed the winding creek",
    "bring those warm coats for our fifth voyage",
    "warm ginger tea soothed my sore throat quickly",
    "his shy child picked five fresh wild plums",
    "watch them weave blue yarn by firelight tonight",
    "our sofa is cozy after a long winter hike",
    "fresh figs with ripe lime are worth trying",
    "bright yellow tulips swayed beside the wooden fence",
    "we love fresh peaches from those quiet hills",
    "a rare ruby ring sparkled by campfire light",
    "he poured frothy milk into each ceramic mug",
    "cool ocean waves washed smooth pebbles up shore",
    "raw oysters pair nicely with crisp white wine",
    "a brave fox slipped halfway into the olive grove",
]

UNIVERSAL_ONBOARDING_20: list[str] = UNIVERSAL_ONBOARDING_25[:20]


def check_onboard_list(phrases: Sequence[str] | None = None) -> list[tuple[str, str]]:
    """Every (onboard phrase, other phrase) pair that breaks the near-copy rule.

    Checks against `COMMANDS`, `ALLOWED`, `OFF_LIST`, `CLASSIFIER`, `REQUESTS`,
    `TRAIN_REQUESTS`, and pairwise against each other. Empty means the list is clean.
    """
    from .phrases import ALLOWED, CLASSIFIER, COMMANDS, OFF_LIST
    from .requests import REQUESTS, check_list, is_near_copy
    from .train_requests import TRAIN_REQUESTS

    script = list(UNIVERSAL_ONBOARDING_25 if phrases is None else phrases)
    forbidden = list(
        dict.fromkeys([*COMMANDS, *ALLOWED, *OFF_LIST, *CLASSIFIER, *REQUESTS, *TRAIN_REQUESTS])
    )
    bad = check_list(script, forbidden)
    bad += [(a, b) for i, a in enumerate(script) for b in script[i + 1 :] if is_near_copy(a, b)]
    return bad


if __name__ == "__main__":
    from .phrases import ALLOWED, CLASSIFIER, COMMANDS, OFF_LIST
    from .requests import REQUESTS
    from .train_requests import TRAIN_REQUESTS

    forbidden_count = len(
        list(dict.fromkeys([*COMMANDS, *ALLOWED, *OFF_LIST, *CLASSIFIER, *REQUESTS, *TRAIN_REQUESTS]))
    )
    all_bad = check_onboard_list()
    for label, script in (
        ("UNIVERSAL_ONBOARDING_20", UNIVERSAL_ONBOARDING_20),
        ("UNIVERSAL_ONBOARDING_25", UNIVERSAL_ONBOARDING_25),
    ):
        rc = coverage_report(script, COMMANDS)
        rr = coverage_report(script, REQUESTS)
        pairs = len(script) * forbidden_count + len(script) * (len(script) - 1) // 2
        bad = check_onboard_list(script)
        print(
            f"{label}: {len(script)} phrases | {rc['total_words']} words "
            f"({rc['unique_words']} unique) | ~{rc['estimated_active_mouthing_seconds']:.1f}s active mouthing"
        )
        print(
            f"  Visemes: {rc['visemes_covered']}/{rc['visemes_total']} ({rc['viseme_coverage_14']:.1%}) | "
            f"Phonemes: {rc['phonemes_covered']}/{rc['phonemes_total']} ({rc['phoneme_coverage_39']:.1%})"
        )
        print(
            f"  COMMANDS bigrams: {rc['target_viseme_bigrams_covered']}/{rc['target_viseme_bigrams_total']} "
            f"({rc['target_viseme_bigram_coverage']:.1%}) | "
            f"REQUESTS bigrams: {rr['target_viseme_bigrams_covered']}/{rr['target_viseme_bigrams_total']} "
            f"({rr['target_viseme_bigram_coverage']:.1%})"
        )
        print(f"  Near-copies: {len(bad)} / {pairs} pairs checked")
        for a, b in bad:
            print(f"    {a!r} ~ {b!r}")
    raise SystemExit(1 if all_bad else 0)


# 10 completely unseen evaluation prompts (disjoint from UNIVERSAL_ONBOARDING_20)
# to measure real onboarding quality right after 21s tuning.
ONBOARD_EVAL_PROMPTS: tuple[str, ...] = (
    "open mail app",
    "scroll down a page",
    "turn up the volume",
    "close this tab",
    "what time is it",
    "check the weather in denver for tomorrow",
    "remind me to buy milk on the way home",
    "summarize this article in two short sentences",
    "find a cheap flight to chicago next weekend",
    "send a quick message to confirm our meeting",
)
