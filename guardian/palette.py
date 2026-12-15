"""Single teal scale for Qt, Tk and OpenCV, from near-black to ice white."""
CANVAS = "#060f0e"
BG = "#091514"
BG_PANEL = "#102221"
BG_INPUT = "#1b3533"
EDGE = "#294945"
HOVER = "#315854"
FG = "#effffb"
FG_DIM = "#a0c6c1"
ACCENT = "#54e2cb"
ACTIVE = "#86f3e1"
NOTICE = "#bdf9f0"
ALERT = "#e0fffa"
PENDING = "#78cfc3"


def bgr(color: str) -> tuple[int, int, int]:
    return tuple(bytes.fromhex(color[1:])[::-1])
