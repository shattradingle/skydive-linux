"""Linux evdev keycodes and XKB modifier masks for virtual-keyboard-unstable-v1."""
from __future__ import annotations

# Standard XKB modifier bitmasks (for default US layout)
MOD_SHIFT = 1 << 0
MOD_CAPS = 1 << 1
MOD_CTRL = 1 << 2
MOD_ALT = 1 << 3
MOD_MOD2 = 1 << 4   # NumLock
MOD_SUPER = 1 << 6  # Mod4 / Meta / Super

MODIFIER_NAMES: dict[str, tuple[int, int]] = {
    # name -> (evdev_keycode, xkb_mod_mask)
    "shift": (42, MOD_SHIFT),
    "lshift": (42, MOD_SHIFT),
    "rshift": (54, MOD_SHIFT),
    "ctrl": (29, MOD_CTRL),
    "control": (29, MOD_CTRL),
    "lctrl": (29, MOD_CTRL),
    "rctrl": (97, MOD_CTRL),
    "alt": (56, MOD_ALT),
    "option": (56, MOD_ALT),
    "lalt": (56, MOD_ALT),
    "ralt": (100, MOD_ALT),
    "super": (125, MOD_SUPER),
    "meta": (125, MOD_SUPER),
    "cmd": (125, MOD_SUPER),
    "command": (125, MOD_SUPER),
    "win": (125, MOD_SUPER),
    "lsuper": (125, MOD_SUPER),
    "rsuper": (126, MOD_SUPER),
}

NAMED_KEYS: dict[str, int] = {
    "esc": 1, "escape": 1,
    "backspace": 14, "bs": 14,
    "tab": 15,
    "enter": 28, "return": 28, "ret": 28,
    "space": 57, " ": 57,
    "capslock": 58, "caps": 58,
    "f1": 59, "f2": 60, "f3": 61, "f4": 62, "f5": 63, "f6": 64,
    "f7": 65, "f8": 66, "f9": 67, "f10": 68, "f11": 87, "f12": 88,
    "home": 102, "up": 103, "pageup": 104, "pgup": 104,
    "left": 105, "right": 106, "end": 107, "down": 108,
    "pagedown": 109, "pgdn": 109, "insert": 110, "ins": 110,
    "delete": 111, "del": 111,
    "print": 99, "printscreen": 99, "sysrq": 99,
    "pause": 119, "menu": 139,
    "volumeup": 115, "volumedown": 114, "mute": 113,
    "playpause": 164, "nextsong": 163, "previoussong": 165,
}

# Printable US QWERTY ASCII -> (evdev_keycode, needs_shift)
CHAR_TO_KEY: dict[str, tuple[int, bool]] = {
    "1": (2, False), "!": (2, True),
    "2": (3, False), "@": (3, True),
    "3": (4, False), "#": (4, True),
    "4": (5, False), "$": (5, True),
    "5": (6, False), "%": (6, True),
    "6": (7, False), "^": (7, True),
    "7": (8, False), "&": (8, True),
    "8": (9, False), "*": (9, True),
    "9": (10, False), "(": (10, True),
    "0": (11, False), ")": (11, True),
    "-": (12, False), "_": (12, True),
    "=": (13, False), "+": (13, True),
    "\t": (15, False),
    "q": (16, False), "Q": (16, True),
    "w": (17, False), "W": (17, True),
    "e": (18, False), "E": (18, True),
    "r": (19, False), "R": (19, True),
    "t": (20, False), "T": (20, True),
    "y": (21, False), "Y": (21, True),
    "u": (22, False), "U": (22, True),
    "i": (23, False), "I": (23, True),
    "o": (24, False), "O": (24, True),
    "p": (25, False), "P": (25, True),
    "[": (26, False), "{": (26, True),
    "]": (27, False), "}": (27, True),
    "\n": (28, False), "\r": (28, False),
    "a": (30, False), "A": (30, True),
    "s": (31, False), "S": (31, True),
    "d": (32, False), "D": (32, True),
    "f": (33, False), "F": (33, True),
    "g": (34, False), "G": (34, True),
    "h": (35, False), "H": (35, True),
    "j": (36, False), "J": (36, True),
    "k": (37, False), "K": (37, True),
    "l": (38, False), "L": (38, True),
    ";": (39, False), ":": (39, True),
    "'": (40, False), '"': (40, True),
    "`": (41, False), "~": (41, True),
    "\\": (43, False), "|": (43, True),
    "z": (44, False), "Z": (44, True),
    "x": (45, False), "X": (45, True),
    "c": (46, False), "C": (46, True),
    "v": (47, False), "V": (47, True),
    "b": (48, False), "B": (48, True),
    "n": (49, False), "N": (49, True),
    "m": (50, False), "M": (50, True),
    ",": (51, False), "<": (51, True),
    ".": (52, False), ">": (52, True),
    "/": (53, False), "?": (53, True),
    " ": (57, False),
}

# Symbolic hotkeys mapped to Linux/Hyprland chords
SYMBOLIC_HOTKEYS: dict[str, list[str]] = {
    "copy": ["ctrl", "c"],
    "paste": ["ctrl", "v"],
    "cut": ["ctrl", "x"],
    "undo": ["ctrl", "z"],
    "redo": ["ctrl", "shift", "z"],
    "selectAll": ["ctrl", "a"],
    "find": ["ctrl", "f"],
    "save": ["ctrl", "s"],
    "newTab": ["ctrl", "t"],
    "closeTab": ["ctrl", "w"],
    "reopenTab": ["ctrl", "shift", "t"],
    "addressBar": ["ctrl", "l"],
    "refresh": ["ctrl", "r"],
    "focusNextWindow": ["alt", "tab"],
    "spaceLeft": ["super", "left"],
    "spaceRight": ["super", "right"],
    "spotlight": ["super", "space"],
    "closeWindow": ["super", "q"],
}


def parse_key_spec(spec: str | list[str]) -> tuple[list[tuple[int, int]], int | None]:
    """Parse a key or chord like 'ctrl+shift+t', ['ctrl', 'k'], or 'enter' -> (modifiers, main_keycode).
    Each modifier is (evdev_keycode, xkb_mod_mask).
    """
    if isinstance(spec, list):
        parts = [str(p).strip() for p in spec if str(p).strip()]
        if not parts and spec == [" "]:
            return [], 57
    else:
        if spec == " ":
            return [], 57
        stripped = spec.strip()
        if not stripped:
            return [], None
        if "+" in stripped:
            # Preserve literal '+' as final key (e.g. 'ctrl++') while splitting chord separators.
            raw_parts = stripped.split("+")
            parts = []
            i = 0
            while i < len(raw_parts):
                tok = raw_parts[i].strip()
                if tok:
                    parts.append(tok)
                elif i == len(raw_parts) - 1 and parts:
                    parts.append("+")
                i += 1
        elif "-" in stripped and len(stripped) > 1:
            parts = [p.strip() for p in stripped.split("-") if p.strip()]
        else:
            parts = [stripped]
    if not parts:
        return [], None
    mods: list[tuple[int, int]] = []
    main_code: int | None = None
    for i, part in enumerate(parts):
        low = part.lower()
        is_last = (i == len(parts) - 1)
        if low in MODIFIER_NAMES and (not is_last or len(parts) == 1):
            mods.append(MODIFIER_NAMES[low])
            if len(parts) == 1:
                main_code = MODIFIER_NAMES[low][0]
        elif low in NAMED_KEYS:
            main_code = NAMED_KEYS[low]
        elif len(part) == 1 and part in CHAR_TO_KEY:
            code, need_shift = CHAR_TO_KEY[part]
            if need_shift and not any(m[1] == MOD_SHIFT for m in mods):
                mods.append((42, MOD_SHIFT))
            main_code = code
        elif len(low) == 1 and low in CHAR_TO_KEY:
            code, _ = CHAR_TO_KEY[low]
            main_code = code
        else:
            raise ValueError(f"Unknown key token: {part!r} in {spec!r}")
    return mods, main_code
