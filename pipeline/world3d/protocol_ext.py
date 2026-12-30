"""Additional fields from the v550 client, protocol version 282.

These functions decode individual records, without changing simulation state.
They raise ValueError on an invalid record. Offsets include the opcode.
"""

from .protocol import decode_player_state

EXTENDED_FIELDS = """\
0x0a   Wire field and decoded value (u8 unless specified)
 1     slot (low 6), team (0x40 first, then 0x80)
 2     vehicle_type (EVt, low 3), disable_vehicle (bit 6), active (inverse bit 7)
 3:7   hp, max_hp (two little-endian binary16 values)
 7     visible, can_enter_vehicle, missile_locked, invulnerable (bits 0..3)
       map_visible_flag (bit 7, only applied with teams)
 8     fire_circle_fraction (/255 below max_players), else no_driver_timer
 9     hit_direction (degrees)
10     squad
11     model (low nibble)
12     EFlags4 (jump_higher through ghost_charge)
13     EFlags3 (disable_client_sim through energy_can_max), scale
14     fire_mode (low 3, 1 single, 2 auto, 4 burst)
15     ping (x2)
16     kills
17     ammo_count (clipList -> CPersonGun.setAmmoCount)
18     velocity (x0.25, scalar velList)
19     weapon_index (low 5, weaponList), ready_value (entire byte, readyList)
20     highlight_vehicle
21     grenade_count
22     ability_time_left or gun_game_index, depending on game_mode
23     EFlags5 (agro through being_spectated)
26     weapon (EGun, fpsWeaponList)
27:34  weapon_slots (seven EGun codes in key order)
34     free_fall, parachute, crouching (bits 5..7)
35     weapon2 (back weapon, low 6), modifiers (high bits), flash_reducer, silencer
36     passenger
37     reload_timer (byte / 10 seconds), reloading (timer > 0)
38     lock_on_fraction or fuel_fraction (/255), depending on mode and area
39     flare_count (& 0xbf), plane_landing_gear (bit 6)
40     lock_target
41     pickup_type
42     clip_size (capacity)
43     using_first_aid, capture_point_highlight or gun_game_gun_count by mode
44     monster_type (255 becomes -1)

The client applies some values only for the local slot, notably weapon_slots,
highlight_vehicle, pickup_type, can_enter_vehicle and missile_locked. Remote
records can carry defaults. No interpretation is assigned to bytes 24:26.
"""

_FLAGS_3 = (
    "disable_client_sim", "huge", "emote", "taller", "shorter",
    "running", "energy_can", "energy_can_max",
)
_FLAGS_4 = (
    "jump_higher", "ability_ready", "ability_active", "ability_carry", "ghost_charge",
)
_FLAGS_5 = (
    "agro", "healing", "shield", "armor", "ammo_ability", "knockback",
    "radar", "being_spectated",
)


def _flags(value: int, names: tuple[str, ...]) -> dict[str, bool]:
    return {name: bool(value & (1 << bit)) for bit, name in enumerate(names)}


def decode_player_extended(
    raw: bytes, *, game_mode: int | None = None, area: int | None = None,
    max_players: int | None = None,
) -> dict:
    """Decode webguy.Update 0x17e20f2..0x17e41ff, including base fields.

    Supply actual session context to resolve overloaded bytes. Without it
    the corresponding conditional fields are omitted. The returned flags
    reflect the wire, before local effects such as disabling a revived avatar.
    """
    state = decode_player_state(raw)
    if state is None:
        raise ValueError("Expected a valid 45-byte 0x0a player state")
    flags = raw[13]
    # The client tests huge, taller, then shorter in this order.
    scale = 1.0
    if flags & 2:
        scale = 4.0
    elif flags & 8:
        scale = 1.25
    elif flags & 16:
        scale = 0.75
    result = {
        "slot": state.slot,
        "team": state.team,
        "vehicle_type": raw[2] & 7,
        "active": not bool(raw[2] & 128),
        "disable_vehicle": bool(raw[2] & 64),
        "hp": state.hp,
        "max_hp": state.max_hp,
        "visible": bool(raw[7] & 1),
        "can_enter_vehicle": bool(raw[7] & 2),
        "missile_locked": bool(raw[7] & 4),
        "invulnerable": bool(raw[7] & 8),
        "map_visible_flag": bool(raw[7] & 128),
        "hit_direction": state.hit_direction,
        "squad": raw[10],
        "model": raw[11] & 15,
        **_flags(raw[12], _FLAGS_4),
        **_flags(flags, _FLAGS_3),
        "scale": scale,
        "fire_mode": raw[14] & 7,
        "ping": raw[15] * 2,
        "kills": state.kills,
        "ammo_count": raw[17],
        "velocity": raw[18] * 0.25,
        "weapon_index": raw[19] & 31,
        "ready_value": raw[19],
        "highlight_vehicle": raw[20],
        "grenade_count": raw[21],
        **_flags(raw[23], _FLAGS_5),
        "weapon": state.weapon,
        "weapon_slots": tuple(raw[27:34]),
        "free_fall": bool(raw[34] & 32),
        "parachute": bool(raw[34] & 64),
        "crouching": bool(raw[34] & 128),
        "weapon2": state.weapon2,
        "modifiers": state.modifiers,
        "flash_reducer": bool(raw[35] & 64),
        "silencer": bool(raw[35] & 128),
        "passenger": raw[36],
        "reload_timer": raw[37] / 10.0,
        "reloading": raw[37] > 0,
        "flare_count": raw[39] & 0xBF,
        "plane_landing_gear": bool(raw[39] & 64),
        "lock_target": raw[40],
        "pickup_type": raw[41],
        "clip_size": raw[42],
        "monster_type": -1 if raw[44] == 255 else raw[44],
    }
    if max_players is not None:
        if state.slot < max_players:
            result["fire_circle_fraction"] = raw[8] / 255.0
        else:
            result["no_driver_timer"] = raw[8]
    if game_mode is not None:
        if game_mode == 15:  # GunGame
            result["gun_game_index"] = raw[22]
            result["gun_game_gun_count"] = raw[43]
        else:
            result["ability_time_left"] = raw[22]
        if game_mode == 11:  # BattleRoyale
            result["fuel_fraction"] = raw[38] / 255.0
            result["using_first_aid"] = -1 if raw[43] == 255 else raw[43]
        elif area is not None:
            result["lock_on_fraction"] = 0.0 if area == 9 else raw[38] / 255.0
        if game_mode == 7:  # CapturePoint
            result["capture_point_highlight"] = raw[43]
    return result


# GlobalEnums.Eflags129_1 and Eflags129_2, low bit first. sendMouse stores
# at IL2CPP array offsets 43 and 70 (file 0x1209283 and 0x1209622).
_INPUT_FLAGS = (
    "accel", "brake", "steer_right", "steer_left", "crouch", "jump",
    "sprint", "vehicle_collision",
)
_SIM_FLAGS = (
    "client_pos_valid", "client_warped", "process2_warped", "first_person",
    "use_server_cam", "quick_throw", "delta_heading_valid", "iron_sight",
)


def decode_local_flags(raw: bytes) -> dict[str, bool]:
    """Decode 0x81 bytes 27 and 54. Crouch and sprint reflect simulated state."""
    if len(raw) != 60 or raw[0] != 0x81:
        raise ValueError("Expected a 60-byte 0x81 local record")
    return {**_flags(raw[27], _INPUT_FLAGS), **_flags(raw[54], _SIM_FLAGS)}
