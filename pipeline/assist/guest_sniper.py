"""Read the v550 PLAYER menu. This module cannot click or open a browser.

Use only for an already authenticated session at the base. Callers must verify
the active tab, focus, unlocked mouse, viewport and expected state separately.
A guest, a locked loadout and an unrecognized page have no suggested action.
"""

import cv2
import numpy as np

_LOADOUT = (235, 200)
_TILES = {"ar_rifle": (410, 243), "sniper": (670, 307)}
_PLAY = (638, 653)

# Fixed 16 x 8 brightness signatures for small, public interface labels. The
# two readings of a few labels allow the observed pointer over the text.
_PLAYER = (318, 54, 400, 74, 0x000072FE72E673F673F653665D7E0000)
_PLAY_GAME = (562, 642, 709, 666, 0x0000EEFDEEBDEEBDECFDBCFC38FF0000)
_LOADOUT_TITLE = (194, 164, 246, 178, 0x0000000040845FFE5FFC7FFC7FD00000)
_PRESETS = (
    (381, 593, 439, 610, 0x021016F817E817E817E81FF81A100000),  # Load
    (512, 593, 569, 610, 0x00081BB813F01B780F501F5808580000),  # Save
    (640, 593, 713, 610, 0xA404FFECEBE4FFE4EBE4FBF4A0500000),  # Default
)
_SLOT = {
    "ar_rifle": (
        192,
        208,
        280,
        222,
        0x00000D201DE81DF81DD80DD800000000,
        0x01E00DE01DC81DF81DD80DD800000000,
    ),
    "sniper": (
        192,
        208,
        280,
        222,
        0x0000404C7F6E7F7E3F6E7E3608000000,
        0x01E041CC7FEE7FFE3EEE7EB608000000,
    ),
}
_GRID = (
    (324, 126, 378, 139, 0x000062007FFEFBFEF3F657F400040000),  # Primary
    (380, 257, 440, 270, 0x0000000033387BAE7BEE7BAE7BEE00C8),  # AR Rifle
    (509, 257, 569, 270, 0x00000000295839DA39FB39DA39DE0046),  # AK Rifle
    (625, 257, 717, 270, 0x00000000402C7FBC7BBF7BAA7FBE0692),  # Hunting Rifle
    (509, 320, 570, 334, 0x0000000018801FEC1FFC1FFC1FFC0020),  # Shotgun
    (
        629,
        320,
        714,
        334,
        0x00000000406C7F7E7F7F7F7E7E360000,
        0x00F000F0407C7F6E7F7F7F7E7E760800,
    ),  # Sniper Rifle
    (372, 228, 448, 254, 0x00000000000007F02300010001800180),
    (625, 291, 719, 315, 0x000000000F0000007FE07F0078001000),
)
_PRIMARY = {
    "ar_rifle": (324, 144, 412, 171, 0x0000000000001B000300010000000000),
    "sniper": (324, 144, 412, 171, 0x0000000003003FC07F00380000000000),
}


def _matches(brightness, signature, tolerance=6):
    x, y, X, Y, *references = signature
    small = cv2.resize(brightness[y:Y, x:X], (16, 8), interpolation=cv2.INTER_AREA)
    fingerprint = int.from_bytes(np.packbits(small > 78).tobytes(), "big")
    return any(
        (fingerprint ^ reference).bit_count() <= tolerance for reference in references
    )


def _border(green, x, y, X, Y):
    """Require the sides and bottom. Titles interrupt some top edges."""
    return all(
        edge.any(axis=axis).mean() > 0.85
        for edge, axis in (
            (green[y + 10 : Y - 10, x - 2 : x + 3], 1),
            (green[y + 10 : Y - 10, X - 2 : X + 3], 1),
            (green[Y - 2 : Y + 3, x + 12 : X - 12], 0),
        )
    )


def _plain(image, bounds, contents, *, max_red_delta=55):
    """Reject badges, pricing, locks or extra text outside the known content."""
    x, y, X, Y = bounds
    b, g, r = cv2.split(image[y:Y, x:X].astype(np.int16))
    alert = (r > 135) & (r - b > max_red_delta)
    if alert.any():
        return False
    extra = np.maximum.reduce((b, g, r)) > 100
    for a, c, A, C in contents:
        extra[c - y : C - y, a - x : A - x] = False
    return not extra.any()


def menu_state(image):
    """Return player_<weapon>, primary_<weapon>, or None for a BGR screenshot."""
    if (
        not isinstance(image, np.ndarray)
        or image.shape != (720, 1276, 3)
        or image.dtype != np.uint8
    ):
        return None
    b, g, r = cv2.split(image[:678, :760].astype(np.int16))
    green = (g > 100) & (g - b > 42) & (g - r > 42)
    if (
        not _border(green, 520, 636, 755, 671)
        or green[54:74, 318:400].sum() < 300
        or green[642:666, 562:709].sum() < 650
    ):
        return None
    bright = np.maximum.reduce((b, g, r)).astype(np.uint8)
    if not all(
        _matches(bright, label) for label in (_PLAYER, _PLAY_GAME, _LOADOUT_TITLE)
    ):
        return None
    if not _plain(image, (181, 178, 291, 223), [(195, 191, 277, 222)]) or not _plain(
        image, (526, 640, 749, 668), [(565, 643, 707, 665)]
    ):
        return None
    equipped = [name for name, label in _SLOT.items() if _matches(bright, label)]
    if len(equipped) != 1:
        return None
    weapon = equipped[0]
    items = _border(green, 175, 244, 297, 301)
    loadout = _border(green, 175, 170, 297, 228)
    if items == loadout:
        return None
    if items:
        # Loadout itself must be a complete, unselected button. Guest
        # Player has a sign-in prompt in place of preset controls.
        if (
            _border((b > 165) & (g > 165) & (r > 165), 175, 170, 297, 228)
            and (bright[190:208, 200:280] > 78).sum() > 80
            and (bright[445:530, 430:755] > 90).sum() < 12
            and all(_matches(bright, label) for label in _PRESETS)
        ):
            return "player_" + weapon
        return None
    if not _border(green, 314, 131, 420, 182) or not _matches(
        bright, _PRIMARY[weapon], 3
    ):
        return None
    # The guest's three-item row and the return-to-base map must both fail.
    if not all(_matches(bright, label) for label in _GRID):
        return None
    if not _plain(
        image, (352, 214, 468, 270), [(374, 230, 445, 255), (380, 257, 440, 270)]
    ):
        return None
    if not _plain(image, (615, 277, 730, 333), [(625, 293, 719, 333)]):
        return None
    ar = _border(green, 348, 210, 471, 272)
    sniper = _border(green, 611, 273, 733, 335)
    if ar == sniper or ar != (weapon == "ar_rifle"):
        return None
    # In this layout the selected outline is the only green control in
    # the equipment grid. Reject extra buttons and highlights anywhere in it.
    grid = green[190:602, 308:759].copy()
    x, y, X, Y = (347, 208, 473, 275) if ar else (609, 271, 736, 338)
    grid[y - 190 : Y - 190, x - 308 : X - 308] = False
    if (
        grid.sum() > 5
        or green[214:270, 352:468].sum() > 5
        or green[277:333, 615:730].sum() > 5
    ):
        return None
    return "primary_" + weapon


def next_click(image, target):
    """Suggest one position. Recheck a fresh screenshot after every transition."""
    if target not in ("ar_rifle", "sniper"):
        return None
    state = menu_state(image)
    if state is None:
        return None
    if state.startswith("player_"):
        return _LOADOUT
    return _PLAY if state == "primary_" + target else _TILES[target]
