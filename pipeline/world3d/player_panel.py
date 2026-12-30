"""Register the Items and Play Game borders before checking Player labels."""
import cv2
import numpy as np


def play_footer(image, diagnostics):
    """Recognize the in-match footer even when the Items tab is hidden."""
    from assist import guest_sniper as menu

    if image.shape != (720, 1276, 3):
        return False
    b, g, r = cv2.split(image.astype(np.int16))
    green = (g > 100) & (g - b > 42) & (g - r > 42)
    stats = cv2.connectedComponentsWithStats(green.astype(np.uint8))[2][1:]
    play = [(int(x), int(y), int(w), int(h)) for x, y, w, h, n in stats
            if n >= 250 and abs(x+w/2-638) <= 5 and 530 <= y <= 675
            and 185 <= w <= 285 and abs(h-w*36/236) <= 3]
    if len(play) != 1:
        return False
    x, y, w, h = play[0]
    scale = w / 236.
    # Register the independent white Change Server button from the green
    # Play Game button. Only the M key can be used after identification.
    matrix = np.float32([[scale, 0, x+(w-1)/2-scale*637.5],
                         [0, scale, y+(h-1)/2-scale*653.5]])
    aligned = cv2.warpAffine(image, matrix, (1276, 720),
                             flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    b, g, r = cv2.split(aligned.astype(np.int16))
    green = (g > 100) & (g-b > 42) & (g-r > 42)
    white = aligned.min(axis=2) > 125
    if (not menu._border(green, 520, 636, 755, 671)
            or not menu._border(white, 944, 640, 1099, 666)
            or menu._border(green, 175, 170, 297, 228)
            or green[642:666, 562:709].sum() < 650):
        return False
    bright = aligned.max(axis=2)
    change_server = (953, 643, 1091, 664, 0x247E7E3E7E3E7E7E7E00000000)
    for x, y, X, Y, *refs in (menu._PLAY_GAME, change_server):
        if not any(menu._matches(bright, (x+dx, y+dy, X+dx, Y+dy, *refs))
                   for dx in (0,-1,1,-2,2) for dy in (0,-1,1,-2,2)):
            return False
    diagnostics["play_footer"] = play[0]
    return True


def guest_labels(image, diagnostics):
    """Verify all five guest labels after border alignment on a scaled display."""
    from assist import guest_sniper as menu
    from assist.respawn import _CREATE_ACCOUNT, _SIGN_IN

    b, g, r = cv2.split(image.astype(np.int16))
    green = (g > 100) & (g - b > 42) & (g - r > 42)
    if (not menu._border(green, 175, 244, 297, 301)
            or menu._border(green, 175, 170, 297, 228)
            or not menu._border(green, 520, 636, 755, 671)
            or green[54:74, 318:400].sum() < 300
            or green[642:666, 562:709].sum() < 650):
        return False
    bright = image.max(axis=2)
    # Unity rounds the origin of each individual text box to a device
    # pixel. Keep the existing signature thresholds and vary only origin.
    labels = (menu._PLAYER, menu._PLAY_GAME, menu._SLOT["ar_rifle"], _CREATE_ACCOUNT, _SIGN_IN)
    checks = [any(menu._matches(bright, (x+dx, y+dy, X+dx, Y+dy, *refs))
                  for dx in (0,-1,1,-2,2) for dy in (0,-1,1,-2,2))
              for x, y, X, Y, *refs in labels]
    diagnostics["labels"] = checks
    return all(checks)


def align_items(image, diagnostics):
    """Map two independent green borders to the reference 1276 x 720 menu."""
    b, g, r = cv2.split(image.astype(np.int16))
    green = (g > 100) & (g - b > 42) & (g - r > 42)
    stats = cv2.connectedComponentsWithStats(green.astype(np.uint8))[2][1:]
    boxes = [(int(x), int(y), int(w), int(h)) for x, y, w, h, n in stats
             if n >= 200 and 85 <= w <= 310 and 23 <= h <= 85]
    diagnostics["borders"] = boxes[:8]
    items = [box for box in boxes if 100 <= box[0] <= 260 and 145 <= box[1] <= 330
             and 95 <= box[2] <= 150 and 42 <= box[3] <= 74]
    play = [box for box in boxes if abs(box[0] + box[2]/2 - 638) <= 6
            and 515 <= box[1] <= 690 and 185 <= box[2] <= 285]
    if len(items) != 1 or len(play) != 1:
        return None
    x, y, w, h = items[0]
    u, v, a, b = play[0]
    sx = (u + a/2 - x - w/2) / (638 - 236.5)
    sy = (v + b/2 - y - h/2) / (654 - 273)
    if (not .78 <= sx <= 1.2 or not .78 <= sy <= 1.2
            or abs(w - 123*sx) > 4 or abs(h - 58*sy) > 4
            or abs(a - 236*sx) > 4 or abs(b - 36*sy) > 4):
        return None
    # Antialiasing can add one row to either border. For a pure
    # translation use the mean offset and avoid resampling glyphs.
    if abs(sx-1) <= .005 and abs(sy-1) <= .005:
        tx = round((u + a/2 - 638 + x + w/2 - 236.5) / 2)
        ty = round((v + b/2 - 654 + y + h/2 - 273) / 2)
        return cv2.warpAffine(image, np.float32([[1, 0, -tx], [0, 1, -ty]]), (1276, 720))
    # Pixel centres, not the corner of the first pixel.
    transform = np.float32([[sx, 0, u+(a-1)/2 - sx*637.5],
                            [0, sy, v+(b-1)/2 - sy*653.5]])
    return cv2.warpAffine(image, transform, (1276, 720),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
