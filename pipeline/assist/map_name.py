"""Recognize the white map caption on the 1276 x 720 guest HUD, offline."""

import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np


def _catalog():
    path = Path(__file__).with_name("map_captions.json")
    urls = json.loads(path.read_text(encoding="utf-8"))
    # Literal captions verified on archived frames, outside the public directory.
    for name in (
        "Cologne",
        "Criss Cross",
        "Containers",
        "Space Station",
        "Only Snipers",
        "Pyramid",
        "Zen Garden",
    ):
        urls.setdefault(name, None)
    return urls


# Simple strokes on a 10 by 9 grid, drawn into each 8-pixel-wide cell.
# Each tuple is a separate polyline. Only characters in the catalog are needed.
_STROKES = {
    "'": [(5, 0, 5, 3)],
    "-": [(1, 5, 9, 5)],
    "1": [(1, 2, 5, 0, 5, 9), (1, 9, 9, 9)],
    "5": [(10, 0, 0, 0, 0, 4, 7, 4, 10, 5, 10, 8, 7, 9, 2, 9, 0, 8)],
    "A": [(0, 9, 5, 0, 10, 9), (2, 7, 8, 7)],
    "B": [(0, 0, 7, 0, 9, 1, 9, 3, 7, 4, 0, 4, 7, 4, 10, 5, 10, 8, 7, 9, 0, 9, 0, 0)],
    "C": [(10, 2, 9, 1, 7, 0, 3, 0, 0, 2, 0, 7, 3, 9, 7, 9, 9, 8, 10, 7)],
    "D": [(0, 0, 6, 0, 10, 2, 10, 7, 6, 9, 0, 9, 0, 0)],
    "E": [(10, 0, 0, 0, 0, 9, 10, 9), (0, 5, 8, 5)],
    "F": [(10, 0, 0, 0, 0, 9), (0, 5, 9, 5)],
    "G": [(10, 2, 7, 0, 3, 0, 0, 2, 0, 7, 3, 9, 7, 9, 10, 8, 10, 5, 5, 5)],
    "H": [(0, 0, 0, 9), (10, 0, 10, 9), (0, 5, 10, 5)],
    "I": [(0, 0, 10, 0), (5, 0, 5, 9), (0, 9, 10, 9)],
    "K": [(0, 0, 0, 9), (10, 0, 0, 5), (4, 4, 10, 9)],
    "L": [(0, 0, 0, 9, 10, 9)],
    "M": [(0, 9, 0, 0, 5, 5, 10, 0, 10, 9)],
    "N": [(0, 9, 0, 0, 10, 9, 10, 0)],
    "O": [(3, 0, 7, 0, 10, 2, 10, 7, 7, 9, 3, 9, 0, 7, 0, 2, 3, 0)],
    "P": [(0, 9, 0, 0, 7, 0, 10, 1, 10, 4, 7, 5, 0, 5)],
    "S": [(10, 2, 7, 0, 3, 0, 0, 1, 0, 3, 3, 4, 8, 5, 10, 6, 10, 8, 7, 9, 3, 9, 0, 7)],
    "T": [(-1, 0, 11, 0), (5, 0, 5, 9)],
    "U": [(0, 0, 0, 7, 3, 9, 7, 9, 10, 7, 10, 0)],
    "V": [(0, 0, 5, 9, 10, 0)],
    "W": [(-2, 0, 1, 9, 5, 0, 9, 9, 12, 0)],
    "Y": [(-1, 0, 5, 5, 11, 0), (5, 5, 5, 9)],
    "Z": [(0, 0, 10, 0, 0, 9, 10, 9)],
}
_STROKES["Q"] = _STROKES["O"] + [(5, 8, 9, 10)]
_STROKES["R"] = _STROKES["P"] + [(5, 5, 10, 9)]


def _letter(char):
    canvas = np.zeros((80, 64), np.uint8)
    for path in _STROKES[char]:
        points = np.reshape(path, (-1, 2)) * (3.8, 7.5) + (12, 8)
        cv2.polylines(canvas, [points.round().astype(np.int32)], False, 255, 10)
    return cv2.resize(canvas, (8, 10), interpolation=cv2.INTER_AREA).astype(np.float32)


def _normalize(data):
    delta = data - data.mean(axis=-1, keepdims=True)
    return delta / np.maximum(np.linalg.norm(delta, axis=-1, keepdims=True), 1.0)


_URLS = _catalog()
# Captions confirmed against the corresponding published overviews.
_ALIASES = {
    "Three Lane": "Lanes",
    "Dwarf's Dungeon": "Dwarf Dungeon",
    "Cyber Tribute": "Tribute - Cyberpunk",
}
_NAMES = tuple(_URLS) + tuple(_ALIASES)
_CHARS = tuple(_STROKES)
_FONT = _normalize(np.stack([_letter(c).ravel() for c in _CHARS]))
_HALF = max(map(len, _NAMES)) + 2


def _layout():
    # The first character is half the title width to the left of x=1145.
    # Odd and even lengths share cells on a four-pixel stride.
    names, positions, letters, blanks = [], [], [], []
    for i, name in enumerate(_NAMES):
        left = _HALF - len(name)
        # Reject a known name embedded inside an unknown longer label.
        blanks.extend((i, left + 2 * j) for j in (-1, len(name)))
        for j, char in enumerate(name.upper()):
            if char != " ":
                names.append(i)
                positions.append(left + 2 * j)
                letters.append(_CHARS.index(char))
            else:
                blanks.append((i, left + 2 * j))
    return np.array(names), np.array(positions), np.array(letters), np.array(blanks).T


_IDS, _POS, _LETTERS, (_EMPTY_ID, _EMPTY_POS) = _layout()
_COUNTS = np.bincount(_IDS)


def _scores(image):
    roi = image[525:535, 1145 - 4 * _HALF : 1145 + 4 * _HALF].min(axis=2)
    windows = np.lib.stride_tricks.sliding_window_view(roi, 8, axis=1)
    cells = windows[:, ::4, :].transpose(1, 0, 2).reshape(-1, 80).astype(np.float32)
    # Normalize per letter so that a wall/sky boundary does not hide the title.
    match = np.einsum("ij,kj->ik", _normalize(cells), _FONT)
    match[cells.std(axis=1) < 6] = 0
    scores = np.bincount(_IDS, match[_POS, _LETTERS]) / _COUNTS
    extra = match[_EMPTY_POS].max(axis=1) > 0.72
    scores[_EMPTY_ID[extra]] = 0
    return scores


def _vote(image):
    if (
        not isinstance(image, np.ndarray)
        or image.shape != (720, 1276, 3)
        or image.dtype != np.uint8
    ):
        return None
    scores = _scores(image)
    runner_up, best = np.argsort(scores)[-2:]
    if scores[best] >= 0.65 and scores[best] - scores[runner_up] >= 0.08:
        return _NAMES[best]
    return None


def name_vote(image):
    """Canonical name from one frame. Confirm with a second vote before use."""
    vote = _vote(image)
    return _ALIASES.get(vote, vote)


def identify(images: Iterable[np.ndarray]) -> dict | None:
    """Read one match. Require at least two agreeing frames and no conflicting vote."""
    votes = Counter(filter(None, map(_vote, images)))
    if len(votes) != 1:
        return None
    caption, count = votes.most_common(1)[0]
    if count < 2:
        return None
    name = _ALIASES.get(caption, caption)
    result = {"name": name, "url": _URLS[name], "votes": count}
    if name != caption:
        result["caption"] = caption
    return result
