"""Shortest manoeuvres for a car that can drive forwards and backwards.

In an empty space, the shortest way between two poses for a car with a limited turning
circle is always one of 48 patterns of full-lock arcs and straight lines. This was proved
by Reeds and Shepp in 1990 ("Optimal paths for a car that goes both forwards and
backwards"), and the formula numbers below refer to their paper.

Every candidate is checked by driving it on paper, so that a mistake in a formula could
only make a path longer, never wrong.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

# One piece of a path: steering ("L", "S" or "R") and signed length, in turning radii.
Piece = tuple[str, float]


def all_curves(x: float, y: float, heading: float) -> Iterator[tuple[Piece, ...]]:
    """Every pattern from the origin to a pose. Distances are in turning radii."""
    cos, sin = math.cos(heading), math.sin(heading)
    # The formulas cover one pattern each. Mirroring left/right, swapping forwards and
    # backwards, and driving the path from its end give the others.
    back_x, back_y = x * cos + y * sin, x * sin - y * cos
    for kinds, formula, reversible in _FORMULAS:
        for from_end in (False, True) if reversible else (False,):
            px, py = (back_x, back_y) if from_end else (x, y)
            for swap in (1, -1):
                for mirror in (1, -1):
                    lengths = formula(swap * px, mirror * py, swap * mirror * heading)
                    if lengths is None:
                        continue
                    letters = kinds if mirror == 1 else kinds.translate(_MIRROR)
                    pieces = [(kind, swap * length) for kind, length in zip(letters, lengths)]
                    if from_end:
                        pieces.reverse()
                    pieces = tuple(piece for piece in pieces if abs(piece[1]) > 1e-9)
                    if _arrives(pieces, x, y, heading):
                        yield pieces


_MIRROR = str.maketrans("LR", "RL")


def _arrives(pieces: tuple[Piece, ...], x: float, y: float, heading: float) -> bool:
    end = drive(pieces)
    return (math.hypot(end[0] - x, end[1] - y) < 1e-6
            and abs(_turn(end[2] - heading)) < 1e-6)


def drive(pieces: tuple[Piece, ...]) -> tuple[float, float, float]:
    """Where a path that starts at the origin ends."""
    x = y = heading = 0.0
    for kind, length in pieces:
        x, y, heading = advance(x, y, heading, {"L": 1.0, "S": 0.0, "R": -1.0}[kind], length)
    return x, y, heading


def advance(x: float, y: float, heading: float, curvature: float, distance: float):
    """Move along an arc (or a line, if the curvature is zero)."""
    if curvature == 0.0:
        return (x + distance * math.cos(heading), y + distance * math.sin(heading), heading)
    turned = heading + curvature * distance
    return (x + (math.sin(turned) - math.sin(heading)) / curvature,
            y - (math.cos(turned) - math.cos(heading)) / curvature, turned)


def _turn(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _polar(x: float, y: float) -> tuple[float, float]:
    return math.hypot(x, y), math.atan2(y, x)


def _lsl(x, y, phi):  # 8.1
    u, t = _polar(x - math.sin(phi), y - 1 + math.cos(phi))
    v = _turn(phi - t)
    return (t, u, v) if t >= 0 and v >= 0 else None


def _lsr(x, y, phi):  # 8.2
    distance, angle = _polar(x + math.sin(phi), y - 1 - math.cos(phi))
    if distance < 2:
        return None
    u = math.sqrt(distance**2 - 4)
    t = _turn(angle + math.atan2(2, u))
    v = _turn(t - phi)
    return (t, u, v) if t >= 0 and v >= 0 else None


def _lrl(x, y, phi):  # 8.3 and 8.4
    distance, angle = _polar(x - math.sin(phi), y - 1 + math.cos(phi))
    if distance > 4:
        return None
    u = -2 * math.asin(distance / 4)
    t = _turn(angle + u / 2 + math.pi)
    v = _turn(phi - t + u)
    return (t, u, v) if t >= 0 and u <= 0 else None


def _tau_omega(u, v, xi, eta, phi):
    delta = _turn(u - v)
    a = math.sin(u) - math.sin(delta)
    b = math.cos(u) - math.cos(delta) - 1
    first = math.atan2(eta * a - xi * b, xi * a + eta * b)
    second = 2 * (math.cos(delta) - math.cos(v) - math.cos(u)) + 3
    tau = _turn(first + math.pi) if second < 0 else _turn(first)
    return tau, _turn(tau - u + v - phi)


def _lrlr_plus(x, y, phi):  # 8.7
    xi, eta = x + math.sin(phi), y - 1 - math.cos(phi)
    rho = (2 + math.hypot(xi, eta)) / 4
    if rho > 1:
        return None
    u = math.acos(rho)
    t, v = _tau_omega(u, -u, xi, eta, phi)
    return (t, u, -u, v) if t >= 0 and v <= 0 else None


def _lrlr_minus(x, y, phi):  # 8.8
    xi, eta = x + math.sin(phi), y - 1 - math.cos(phi)
    rho = (20 - xi**2 - eta**2) / 16
    if not 0 <= rho <= 1:
        return None
    u = -math.acos(rho)
    t, v = _tau_omega(u, u, xi, eta, phi)
    return (t, u, u, v) if t >= 0 and v >= 0 else None


def _lrsl(x, y, phi):  # 8.9
    rho, angle = _polar(x - math.sin(phi), y - 1 + math.cos(phi))
    if rho < 2:
        return None
    r = math.sqrt(rho**2 - 4)
    u = 2 - r
    t = _turn(angle + math.atan2(r, -2))
    v = _turn(phi - math.pi / 2 - t)
    return (t, -math.pi / 2, u, v) if t >= 0 and u <= 0 and v <= 0 else None


def _lrsr(x, y, phi):  # 8.10
    rho, t = _polar(-(y - 1 - math.cos(phi)), x + math.sin(phi))
    if rho < 2:
        return None
    u = 2 - rho
    v = _turn(t + math.pi / 2 - phi)
    return (t, -math.pi / 2, u, v) if t >= 0 and u <= 0 and v <= 0 else None


def _lrslr(x, y, phi):  # 8.11
    xi, eta = x + math.sin(phi), y - 1 - math.cos(phi)
    rho = math.hypot(xi, eta)
    if rho < 2:
        return None
    u = 4 - math.sqrt(rho**2 - 4)
    if u > 0:
        return None
    t = _turn(math.atan2((4 - u) * xi - 2 * eta, -2 * xi + (u - 4) * eta))
    v = _turn(t - phi)
    return (t, -math.pi / 2, u, -math.pi / 2, v) if t >= 0 and v >= 0 else None


_FORMULAS = (  # steering pattern, formula, whether driving it from the end is different
    ("LSL", _lsl, False), ("LSR", _lsr, False), ("LRL", _lrl, True),
    ("LRLR", _lrlr_plus, False), ("LRLR", _lrlr_minus, False),
    ("LRSL", _lrsl, True), ("LRSR", _lrsr, True), ("LRSLR", _lrslr, False),
)
