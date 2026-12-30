"""Public client 2605 (v550), protocol 282. No capture files needed.

The raw table covers every EGun, including abilities and non-projectiles.
Only conventional bullet, shotgun and bolt estimates enter the solver.
None establishes drop, projectile radius or a calibrated firing solution.
"""

from struct import Struct

from .ballistics import Weapon

# Metadata InfernalBehaviour.kFeetToMeters, global-metadata.dat 0x40caa0.
FEET_TO_METERS = 0.3048780560493469
BULLET_REACH = 1219.2
SHOTGUN_REACH = 114.3

# WASM addresses here are linear memory unless explicitly labeled file offsets.
RAW_PROVENANCE = {
    "enum": "GlobalEnums.EGun, metadata type 3572",
    "display_name": "49190 EGunToString -> 49115 getWeaponNameLocalized (w30 + id)",
    "getGunName": "49392, pointers at 0x31cc44 up to id 42, then Unknown",
    "itemType": "49396 getItemTypeForGun, i32 at 0x31ccf0",
    "fireRate": "48712, f32 at 0x31c940 -> CPersonGun +48, seconds",
    "fireVel": "48712, f32 at 0x31ca2c -> CPersonGun +68, raw",
    "gPersonGunShootError": "48710, static +8, file 0x1181457..0x1181619",
    "aimKick": "48710, static +0, SAimKick (ww, z, mag)",
    "aimSwaySideKick": "48710, static +4",
    "crouchRecoilH": "48710, static +16",
    "crouchRecoilV": "48710, static +20",
}

_FLOAT = Struct("<f")


def _f32(value: float) -> float:
    return _FLOAT.unpack(_FLOAT.pack(value))[0]


def _row(enum, display, legacy, item, interval, velocity, error, kick, side, crouch):
    # Short decimal constants round-trip to the original binary32 values.
    # Both crouch arrays are identical in this build.
    return {
        "enum": enum, "display_name": display, "getGunName": legacy,
        "itemType": item, "fireRate": interval, "fireVel": velocity,
        "gPersonGunShootError": _f32(error), "aimKick": tuple(map(_f32, kick)),
        "aimSwaySideKick": _f32(side), "crouchRecoilH": _f32(crouch),
        "crouchRecoilV": _f32(crouch),
    }


# EGun -> enum, menu literal, getGunName literal, EItemType, interval, raw
# velocity, shoot error, kick parameters, side kick, crouch recoil factor.
RAW_WEAPON_TABLE: dict[int, dict] = {
    0: _row("M16", "AR Rifle", "AR Rifle", 1, 0.12333498150110245, 40000.0,
             0.25, (5.0, 0.8, 0.03), 0.4, 0.8),
    1: _row("AK47", "AK Rifle", "AK Rifle", 2, 0.125, 40000.0,
             0.35, (5.0, 0.8, 0.035), 0.5, 0.9),
    2: _row("Pistol", "Pistol", "Pistol", 0, 0.25, 40000.0,
             0.4, (5.0, 0.8, 0.045), 1.0, 1.0),
    3: _row("Rifle", "Hunting Rifle", "Hunting Rifle", 3, 0.1538461595773697, 15000.0,
             0.15, (5.0, 0.8, 0.06), 0.6, 0.8),
    4: _row("RPG", "RPG", "RPG", 4, 10.0, 2000.0,
             1.0, (5.0, 0.8, 0.045), 0.5, 1.0),
    5: _row("Shotgun", "Shotgun", "Shotgun", 5, 1.0504201650619507, 4000.0,
             0.0, (5.0, 0.8, 0.16), 0.5, 1.0),
    6: _row("Sniper", "Sniper Rifle", "Sniper Rifle", 6, 2.857142925262451, 4000.0,
             0.1, (5.0, 0.8, 0.12), 0.5, 0.4),
    7: _row("Uzi", "Sub Machine Gun", "Sub Machine Gun", 7, 0.095238097012043, 40000.0,
             0.4, (10.0, 0.6, 0.04), 1.0, 1.0),
    8: _row("GRPG", "Homing Missile", "Homing Missile", -1, 10.0, 2500.0,
             1.5, (5.0, 0.8, 0.02), 0.5, 1.0),
    9: _row("Briefcase", "Package", "Package", -1, 10.0, 250.0,
             0.0, (1.0, 0.1, 0.02), 0.0, 1.0),
    10: _row("Grenade", "Grenade", "Grenade", 8, 5.0, 60.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    11: _row("BGM", "BGM", "BGM", -1, 600.0, 800.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    12: _row("AirStrike", "Air Strike", "Air Strike", -1, 600.0, 250.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    13: _row("Knife", "Knife", "Knife", 9, 1.0, 6.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    14: _row("Parachute", "Parachute", "Parachute", -1, 0.5, 0.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    15: _row("Revolver", "Revolver", "Revolver", 10, 0.6666666865348816, 15000.0,
             0.75, (5.0, 0.8, 0.45), 0.6, 1.0),
    16: _row("Minigun", "Minigun", "Minigun", 11, 0.07999999821186066, 40000.0,
             0.35, (5.0, 0.8, 0.075), 0.6, 1.0),
    17: _row("GrenadeLauncher", "Grenade Launcher", "Grenade Launcher", 12, 0.800000011920929, 270.0,
             1.5, (5.0, 0.8, 0.45), 0.5, 1.0),
    18: _row("SmokeGrenade", "Smoke Grenade", "Smoke Grenade", 13, 5.0, 30.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    19: _row("Fist", "Fist", "Fist", -1, 0.5, 30.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    20: _row("VSS", "VSS", "VSS", 81, 0.10000000149011612, 1000.0,
             0.4, (5.0, 0.8, 0.02), 0.4, 0.7),
    21: _row("Sniper50", ".50 Cal Sniper", ".50 Cal Sniper", 82, 2.857142925262451, 4000.0,
             0.1, (5.0, 0.8, 0.25), 0.7, 0.4),
    22: _row("Crossbow", "Crossbow", "Crossbow", 83, 0.625, 425.0,
             0.1, (5.0, 0.8, 0.01), 0.1, 1.0),
    23: _row("SCAR", "SCAR", "SCAR", 84, 0.10638298094272614, 40000.0,
             0.2, (5.0, 0.8, 0.02), 0.3, 0.7),
    24: _row("Shotgun2", "Tactical Shotgun", "Tactical Shotgun", 85, 0.5252100825309753, 4000.0,
             0.0, (5.0, 0.8, 0.14), 0.5, 1.0),
    25: _row("SMG2", "VEK SMG", "VEK SMG", 87, 0.07999999821186066, 40000.0,
             0.4, (10.0, 0.4, 0.02), 0.7, 1.0),
    26: _row("Desert", "Desert", "LMG", 88, 0.1666666716337204, 40000.0,
             0.4, (5.0, 0.8, 0.45), 0.6, 1.0),
    27: _row("Auto", "Auto", "LMG", 89, 0.10000000149011612, 40000.0,
             0.6, (5.0, 0.8, 0.05), 1.0, 1.0),
    28: _row("BAR", "LMG", "LMG", 90, 0.1538461595773697, 15000.0,
             0.35, (5.0, 0.8, 0.045), 0.6, 0.2),
    29: _row("KBAR", "KBAR", "Unknown", 91, 1.0, 6.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    30: _row("Mace", "Mace", "Unknown", 92, 1.0, 6.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    31: _row("Rubber", "Rubber Chicken", "Unknown", 93, 1.0, 6.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    32: _row("Butterfly", "Butterfly", "Unknown", 94, 1.0, 6.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    33: _row("Chain", "Chainsaw", "Unknown", 95, 2.5, 6.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    34: _row("AK74U", "AK SMG", "Unknown", 96, 0.09090909361839294, 40000.0,
             0.5, (5.0, 0.8, 0.05), 0.6, 1.0),
    35: _row("SVDS", "Auto Sniper", "Unknown", 97, 0.5, 4000.0,
             0.11, (5.0, 0.8, 0.04), 0.3, 0.1),
    36: _row("AR3", "FR36", "Unknown", 98, 0.10638298094272614, 40000.0,
             0.3, (5.0, 0.8, 0.03), 0.4, 0.8),
    37: _row("Sawed", "Sawed", "Unknown", 99, 0.5252100825309753, 4001.0,
             0.0, (5.0, 0.8, 0.16), 0.5, 1.0),
    38: _row("Heal", "Heal", "Unknown", 100, 0.10000000149011612, 40000.0,
             0.1, (5.0, 0.8, 0.045), 1.0, 1.0),
    39: _row("MP7", "MP7", "Unknown", 101, 0.0833333358168602, 40000.0,
             0.2, (10.0, 0.4, 0.02), 0.6, 1.0),
    40: _row("ImplosionGrenade", "Implosion Grenade", "Implosion Grenade", 103, 2.0, 60.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    41: _row("LaserTripMine", "Laser Trip Mine", "Laser Trip Mine", 104, 5.0, 60.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    42: _row("ConcussionGrenade", "Concussion Grenade", "Concussion Grenade", 105, 5.0, 60.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    43: _row("Ability73", "Stealth", "Unknown", -1, 150.0, 1.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    44: _row("Ability74", "Revive", "Unknown", -1, 420.0, 1.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    45: _row("Ability75", "Healing", "Unknown", -1, 180.0, 1.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    46: _row("Ability76", "Speed", "Unknown", -1, 120.0, 1.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    47: _row("Ability77", "Item Spawn", "Unknown", -1, 180.0, 1.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    48: _row("Ability78", "Ammo", "Unknown", -1, 120.0, 1.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    49: _row("Ability79", "Shield", "Unknown", -1, 90.0, 1.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    50: _row("Ability80", "Agro Tank", "Unknown", -1, 150.0, 1.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    51: _row("Ability81", "Max Capacity", "Unknown", -1, 99999.0, 1.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    52: _row("Ability82", "Air Strike", "Unknown", -1, 90.0, 1.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    53: _row("Ability83", "Radar", "Unknown", -1, 15.0, 1.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    54: _row("Ability84", "Knockback", "Unknown", -1, 15.0, 1.0,
             0.1, (5.0, 0.8, 0.02), 0.5, 1.0),
    55: _row("G3A3", "G3A3", "Unknown", 106, 0.10000000149011612, 40000.0,
             0.25, (5.0, 0.8, 0.03), 2.0, 0.9),
    56: _row("GhostAttack", None, "Unknown", -1, 8.0, 1.0,
             0.25, (5.0, 0.8, 0.03), 2.0, 1.0),
    57: _row("M110", "Marksman's Rifle", "Unknown", 107, 0.125, 40000.0,
             0.15, (5.0, 0.8, 0.075), 0.6, 0.8),
    58: _row("Mutant", "Mutant", "Unknown", 108, 0.11764705926179886, 40000.0,
             0.25, (5.0, 0.8, 0.03), 2.0, 0.9),
}

# Use the menu names. The older getGunName calls three different guns LMG.
# w86 has no menu case. Prefix ability slots to distinguish the two Air Strikes.
GUN_NAMES: dict[int, str] = {
    0: "ar_rifle", 1: "ak_rifle", 2: "pistol",
    3: "hunting_rifle", 4: "rpg", 5: "shotgun",
    6: "sniper_rifle", 7: "sub_machine_gun", 8: "homing_missile",
    9: "package", 10: "grenade", 11: "bgm",
    12: "air_strike", 13: "knife", 14: "parachute",
    15: "revolver", 16: "minigun", 17: "grenade_launcher",
    18: "smoke_grenade", 19: "fist", 20: "vss",
    21: "50_cal_sniper", 22: "crossbow", 23: "scar",
    24: "tactical_shotgun", 25: "vek_smg", 26: "desert",
    27: "auto", 28: "lmg", 29: "kbar",
    30: "mace", 31: "rubber_chicken", 32: "butterfly",
    33: "chainsaw", 34: "ak_smg", 35: "auto_sniper",
    36: "fr36", 37: "sawed", 38: "heal",
    39: "mp7", 40: "implosion_grenade", 41: "laser_trip_mine",
    42: "concussion_grenade", 43: "ability_stealth", 44: "ability_revive",
    45: "ability_healing", 46: "ability_speed", 47: "ability_item_spawn",
    48: "ability_ammo", 49: "ability_shield", 50: "ability_agro_tank",
    51: "ability_max_capacity", 52: "ability_air_strike", 53: "ability_radar",
    54: "ability_knockback", 55: "g3a3", 56: "ghost_attack",
    57: "marksmans_rifle", 58: "mutant",
}


def weapon_name_from_code(code: int, weapon2_or_mod: int | None = None) -> str | None:
    """Resolve 0x0a[26]. Byte 35 describes the back weapon and attachments."""
    return GUN_NAMES.get(code)


# Generic bullet/bolt conversion is an estimate based on 4000-raw tracks
# and AR, AK and LMG timing constraints. Crossbow is an extrapolation.
# Published horizontal despawn limits come from the Bullet, Sniper, Bolt
# and Shotgun sections of the Projectiles wiki page. Gravity zero is a
# straight-line approximation. Weapon-specific drop remains unverified.
_BULLET_IDS = (
    0, 1, 2, 3, 5, 6, 7, 15, 16, 20, 21, 22, 23, 24, 25, 26, 27, 28,
    34, 35, 36, 37, 39, 55, 57, 58,
)
# Nine type-129 tracks point back to VSS users. Median end-to-end speed
# is ~610 WU/s, inconsistent with the 1000 raw row times FEET_TO_METERS.
_TRACK_SPEEDS = {20: 610.0}


def _profile(code: int) -> Weapon:
    row = RAW_WEAPON_TABLE[code]
    return Weapon(
        name=GUN_NAMES[code],
        speed=_TRACK_SPEEDS.get(code, row["fireVel"] * FEET_TO_METERS),
        gravity=0.0,
        reach=SHOTGUN_REACH if code in (5, 24, 37) else BULLET_REACH,
        interval=row["fireRate"],
        calibrated=False,
    )


WEAPON_PROFILES: dict[str, Weapon] = {
    GUN_NAMES[code]: _profile(code) for code in _BULLET_IDS
}


def profile_for_name(name: str) -> Weapon:
    """Look up a canonical name. Raise KeyError for unknown or unmodeled items."""
    return WEAPON_PROFILES[name]


# EKeys order, webguy.Start MoveNext (72970), file 0x1803298..0x180335a.
# Keyboard defaults only. Saved rebinding and mouse buttons are independent.
DEFAULT_KEY_BINDINGS: dict[str, str] = {
    "forward": "KeyW",
    "back": "KeyS",
    "left": "KeyA",
    "right": "KeyD",
    "jump": "Space",
    "reload": "KeyR",
    "crouch": "KeyC",
    "use": "KeyF",
    "zoom": "KeyE",
    "flare": "KeyQ",
    "map": "KeyN",
    "menu": "KeyM",
    "emote": "KeyB",
    "leaderboard1": "Tab",
    "leaderboard2": "Backquote",
    "weapon1": "Digit1",
    "weapon2": "Digit2",
    "weapon3": "Digit3",
    "weapon4": "Digit4",
    "weapon5": "Digit5",
    "weapon6": "Digit6",
    "weapon7": "Digit7",
    "sprint": "ControlLeft",
    "breath": "ShiftLeft",
    "fire_mode": "Period",
    "pin_enemy": "KeyZ",
    "quick_throw": "KeyG",
    "pomp": "KeyP",
    "fire": "KeyU",
    "swap": "KeyI",
    "report": "Backslash",
    # Aliases. Slot 5 selects the equipped deployable, which can vary.
    "grenade": "Digit5",
    "interact": "KeyF",
    "aim": "KeyE",
    "ads": "KeyE",
}
