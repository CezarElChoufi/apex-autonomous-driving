"""Turns a wanted acceleration into pedal positions, for a car whose strength is unknown."""

from __future__ import annotations

import math


class Pedals:
    """Learns while driving how strongly this car reacts to its two pedals.

    MetaDrive gives every car a different engine and different brakes. A real control unit
    cannot look those numbers up either: it compares what it asked for with what happened.
    """

    TYPICAL_ENGINE = 2.8  # m/s^2 at full throttle, the first guess
    TYPICAL_BRAKES = 15.0  # m/s^2 at full braking, if the tyres could hold it
    LEARNING = 0.25  # share of each new observation that is believed
    CLEAR = 0.05  # pedal position from which an observation says something
    TYRE_LIMIT = 7.0  # m/s^2; near the limit of the tyres, more pedal changes nothing

    def __init__(self):
        self.engine, self.brakes = self.TYPICAL_ENGINE, self.TYPICAL_BRAKES
        self.position = 0.0  # -1 is full braking, 1 is full throttle

    def press(self, wanted: float, measured: float, speed: float) -> float:
        """`measured` is the acceleration that the previous pedal position caused."""
        if speed > 1.0 and abs(measured) < self.TYRE_LIMIT:
            effect = measured / self.position if abs(self.position) > self.CLEAR else math.nan
            if self.position > 0 and effect > 0:
                effect = min(max(effect, self.TYPICAL_ENGINE / 2), self.TYPICAL_ENGINE * 2)
                self.engine += self.LEARNING * (effect - self.engine)
            elif self.position < 0 and effect > 0:
                effect = min(max(effect, self.TYPICAL_BRAKES / 3), self.TYPICAL_BRAKES * 3)
                self.brakes += self.LEARNING * (effect - self.brakes)
        strength = self.engine if wanted > 0 else self.brakes
        self.position = min(1.0, max(-1.0, wanted / strength))
        return self.position
