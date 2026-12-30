"""Operate the v550 in-game loadout menu.

Requires a signed-in account token (guests have sniper tiles hidden by
``buildMenuWeaponList``) and an allowed location: team base or respawn screen.
"""

SNIPER_GRID_TILES = {
    3: 2,    # Hunting Rifle (page 1)
    6: 5,    # Sniper Rifle (page 1)
    21: 11,  # .50 Cal Sniper (page 1)
}
SECONDARY_SNIPER_CODES = tuple(SNIPER_GRID_TILES)
MELEE_MENU = (("onServerPlayerButton", None), ("onLeftAreaButton", 1),
              ("onLoadoutButton", 3))


def _fist_selected(image):
    """Check selected Player tab, Melee slot and Fist tile in the 1276x720 UI."""
    if image is None or image.shape != (720, 1276, 3):
        return False
    blue, green, red = image.transpose(2, 0, 1)
    selected = (green > 140) & (blue < 70) & (red < 70)
    return (selected[40:82, 315:410].sum() > 200
            and selected[125:190, 645:765].sum() > 300
            and selected[207:213, 475:610].sum() > 90
            and selected[271:275, 475:610].sum() > 90)


def equip_knife(page, read_slots, capture):
    """Only replace Fist with the default Knife. Verify the entire server loadout."""
    before = tuple(read_slots() or ())
    if len(before) != 7 or before[3] != 19:
        return "already_equipped" if len(before) == 7 and before[3] == 13 else "no_fist"
    expected = (*before[:3], 13, *before[4:])
    try:
        sent = send_unity_steps(page, MELEE_MENU)
        if not sent[-1][2] or not _fist_selected(capture()) or tuple(read_slots() or ()) != before:
            return "menu_unverified"
        # The first tile of the selected Melee page is the standard Knife.
        if not send_unity_steps(page, [("onStoreGridButton", 0)])[0][2]:
            return "select_failed"
    finally:
        send_unity_steps(page, [("onStoreCloseButton", None)])
    for _ in range(12):
        if tuple(read_slots() or ()) == expected:
            return "confirmed"
        page.wait_for_timeout(100)
    return "unconfirmed"


def sniper_loadout_steps(gun_code=6, loadout_index=1):
    if gun_code not in SNIPER_GRID_TILES:
        raise ValueError(f"Unsupported sniper gun code {gun_code}")
    if loadout_index not in (0, 1):
        raise ValueError("Loadout index must be 0 (Primary) or 1 (Secondary)")
    return [
        ("onServerPlayerButton", None),
        ("onLeftAreaButton", 1),
        ("onLoadoutButton", int(loadout_index)),
        ("onStoreGridButton", SNIPER_GRID_TILES[gun_code]),
        ("onStoreCloseButton", None),
    ]


def _secondary_sniper_menu(image):
    """Require the secondary tab and the standard, unpriced Sniper Rifle tile."""
    from assist.guest_sniper import _border, _matches, _GRID, _plain
    if image is None or image.shape != (720, 1276, 3):
        return False
    b, g, r = image.transpose(2, 0, 1)
    green = (g > 140) & (b < 70) & (r < 70)
    if not _border(green, 427, 131, 532, 182) or _border(green, 314, 131, 420, 182):
        return False
    bright = image.max(axis=2)
    # The pale stock on a lossless capture has R-B=56. Verify the rifle
    # silhouette as well as the label before allowing this one-level difference.
    return (all(_matches(bright, _GRID[i], 10) for i in (1, 3, 5))
            and _matches(bright, _GRID[7])
            and _plain(image, (615, 277, 730, 333), [(625, 293, 719, 333)], max_red_delta=56))


def equip_sniper(page, read_slots, capture, *, replace_shotgun=False):
    """Keep the AR and other slots. Replacing a shotgun requires explicit opt-in."""
    before = tuple(read_slots() or ())
    # The first live HP sample can precede the populated loadout. Retry
    # reads only, never issue a second selection on a delayed server echo.
    for _ in range(6):
        if len(before) == 7 and any(before):
            break
        page.wait_for_timeout(100)
        before = tuple(read_slots() or ())
    if len(before) != 7 or not any(before):
        return "no_slots"
    if any(w in (6, 21, 35) for w in before):
        return "already_equipped"
    if before[:2] != (0, 23) and not (replace_shotgun and before[:2] == (0, 5)):
        return "other_loadout"
    menu = sniper_loadout_steps(6, 1)
    try:
        if not send_unity_steps(page, menu[:3])[-1][2]:
            return "menu_failed"
        if not _secondary_sniper_menu(capture()) or tuple(read_slots() or ()) != before:
            return "menu_unverified"
        if not send_unity_steps(page, menu[3:4])[0][2]:
            return "select_failed"
    finally:
        send_unity_steps(page, menu[-1:])
    for _ in range(12):
        if tuple(read_slots() or ()) == (0, 6, *before[2:]):
            return "confirmed"
        page.wait_for_timeout(100)
    return "unconfirmed"


def send_unity_steps(page, steps, *, pause_ms=380):
    sent = []
    for method, arg in steps:
        ok = bool(page.evaluate(
            """([m, a, hasArg]) => {
                try {
                    const gi = window.gameInstance;
                    if (!gi || typeof gi.SendMessage !== 'function') return false;
                    if (hasArg) gi.SendMessage('ScriptObject', m, a);
                    else gi.SendMessage('ScriptObject', m);
                    return true;
                } catch (e) { return false; }
            }""", [method, arg, arg is not None]))
        sent.append((method, arg, ok))
        if not ok:
            break
        page.wait_for_timeout(pause_ms)
    return sent
