"""Dependency-free non-English tagger for job titles (used to report a non-English slice).

A title is tagged non-English when any of these hold:
1. it contains a letter outside the Latin script (Cyrillic, Thai, CJK, Arabic, ...);
2. it contains a Latin letter with a diacritic (NFD decomposes it into base + combining mark). English job titles
   almost never carry marks; currency signs, dashes and middle dots are not letters, so they do not count;
3. it has a gender-inclusive marker common in German/French listings: m/w/d, w/m/d, m/f/d, h/f, f/h (with or
   without parentheses; ambiguous pairs such as h/w are not matched);
4. it contains a word from NON_ENGLISH_STOPWORDS: function words of German, French, Spanish, Portuguese, Italian
   and Dutch that are not English words. Words that collide with English or common abbreviations (die, per, van,
   ai, em, da, dos, en, au, e, um) are left out on purpose. "de", "la", "le" count only when written lowercase.

The stop-word list was tuned by reading the gold titles (public origin), so the slice is complete for gold by
construction of that review and recall elsewhere will be lower.

Limits: a title in another Latin-script language with no diacritic, marker or listed stop-word (a bare
"Kassierer") is missed, and an English title with a foreign proper noun that has a diacritic is tagged. This is a
slice heuristic, not language identification.
"""

from __future__ import annotations

import re
import unicodedata

NON_ENGLISH_STOPWORDS = frozenset(
    # German
    "und mit der das dem ein eine einen im zur zum oder auf "
    # French
    "et les des du une pour avec chez dans sur aux "
    # Spanish / Portuguese / Italian
    "el los las del con para por uma una della degli "
    # Dutch
    "het voor een met "
    # content words that are unambiguously non-English and showed up as misses when eyeballing gold titles
    "comercial inmobiliario representante operatore verkoper technische projectleider".split()
)
CASE_SENSITIVE_STOPWORDS = frozenset({"de", "la", "le"})
_WORD_RE = re.compile(r"[^\W\d_]+")
_GENDER_RE = re.compile(r"(?<![\w/])(?:[hf]/[fh]|m/w/d|w/m/d|[mf]/[fm]/[dx]|m/w|w/m)(?![\w/])", re.I)


def is_non_english_title(title: str) -> bool:
    for ch in title:
        if ch.isalpha():
            if "LATIN" not in unicodedata.name(ch, ""):
                return True
            if len(unicodedata.normalize("NFD", ch)) > 1:
                return True
    if _GENDER_RE.search(title):
        return True
    words = _WORD_RE.findall(title)
    return any(w in CASE_SENSITIVE_STOPWORDS or w.lower() in NON_ENGLISH_STOPWORDS for w in words)
