"""
GRID corpus grammar structure.

Every GRID utterance follows a fixed 6-slot grammar, e.g. "place green at B 4 now"
(command, color, preposition, letter, digit, adverb). Reference: Cooke et al.,
"An audio-visual corpus for speech perception and automatic speech recognition."

We treat lip-reading as 6 independent closed-set classification problems (one
per slot) rather than one classifier over whole sentences: whole sentences in
GRID are combinatorially close to unique per utterance, so "sentence identity"
isn't a learnable closed-set target the way our original self-recorded-sentence
design was. Getting every slot right reconstructs the full spoken command, so
this is still a faithful reproduction of "recover speech from mouth motion
alone" -- just scoped to match what GRID actually provides.
"""

from __future__ import annotations

SLOT_ORDER = ["command", "color", "preposition", "letter", "digit", "adverb"]

VOCABS: dict[str, list[str]] = {
    "command": ["bin", "lay", "place", "set"],
    "color": ["blue", "green", "red", "white"],
    "preposition": ["at", "by", "in", "with"],
    "letter": [c for c in "abcdefghijklmnopqrstuvxyz"],  # GRID excludes 'w'
    "digit": ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"],
    "adverb": ["again", "now", "please", "soon"],
}

SLOT_SIZES = {slot: len(VOCABS[slot]) for slot in SLOT_ORDER}

# Tokens in GRID's .align files that mark silence/short-pause, not spoken words.
NON_WORD_TOKENS = {"sil", "sp"}


def word_to_slot_index(slot: str, word: str) -> int:
    vocab = VOCABS[slot]
    word = word.strip().lower()
    if word not in vocab:
        raise ValueError(f"'{word}' is not a known {slot} word. Known: {vocab}")
    return vocab.index(word)


def words_to_slot_labels(words: list[str]) -> list[int]:
    """words: the 6 spoken words in grammar order (silence/pause already stripped)."""
    if len(words) != len(SLOT_ORDER):
        raise ValueError(f"Expected {len(SLOT_ORDER)} words (one per slot), got {len(words)}: {words}")
    return [word_to_slot_index(slot, word) for slot, word in zip(SLOT_ORDER, words)]
