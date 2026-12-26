"""Draw a run on screen. Live runs and replays both draw from the recording."""

from __future__ import annotations

import math

import numpy as np
import pygame
from highway_env.road.graphics import RoadGraphics, WorldSurface
from highway_env.vehicle.graphics import VehicleGraphics
from highway_env.vehicle.kinematics import Vehicle

from apex.interfaces import CAR_LENGTH, CAR_WIDTH, STEP, TrafficState
from apex.road import RoadPath
from apex.scenario import Scenario

ROAD_SIZE = (1200, 440)
PANEL_HEIGHT = 60
PANEL_COLOR = (24, 27, 32)
TEXT_COLOR = (236, 238, 240)
TRAFFIC_COLOR = (100, 200, 255)  # ours is yellow, HighwayEnv's default
SEEN_COLOR = (255, 140, 40)  # outlines: where our driver believes the cars are


class WindowClosed(Exception):
    """The user closed the window before the run ended."""


class Window:
    def __init__(self, scenario: Scenario):
        pygame.display.init()
        pygame.font.init()
        pygame.display.set_caption(f"APEX Autonomous - {scenario.name}")
        self.screen = pygame.display.set_mode((ROAD_SIZE[0], ROAD_SIZE[1] + PANEL_HEIGHT))
        self.view = WorldSurface(ROAD_SIZE, 0, pygame.Surface(ROAD_SIZE))
        self.view.scaling = 7.0  # pixels per metre
        self.view.centering_position = [0.4, 0.5]
        self.font = pygame.font.Font(None, 28)
        self.clock = pygame.time.Clock()
        path = RoadPath(scenario.road)
        self.road = path.build_road()
        self.car = Vehicle(self.road, path.position(0.0))
        self.others: dict[int, Vehicle] = {}

    def show(self, row: dict, traffic: tuple[TrafficState, ...] = (),
             seen: tuple[TrafficState, ...] = ()) -> None:
        """Draw one recorded step, then wait so that playback runs at normal speed."""
        if any(event.type == pygame.QUIT for event in pygame.event.get()):
            raise WindowClosed
        self._place(self.car, row["x"], row["y"], row["heading"])
        self.car.action["steering"] = -row["steering"]
        self.view.move_display_window_to(self.car.position)
        RoadGraphics.display(self.road, self.view)
        for state in traffic:
            if state.id not in self.others:
                self.others[state.id] = Vehicle(self.road, (0.0, 0.0))
                self.others[state.id].color = TRAFFIC_COLOR
            self._place(self.others[state.id], state.x, state.y, state.heading)
            VehicleGraphics.display(self.others[state.id], self.view)
        VehicleGraphics.display(self.car, self.view)
        for state in seen:
            pygame.draw.polygon(self.view, SEEN_COLOR, self._outline(state), 2)

        self.screen.fill(PANEL_COLOR)
        self.screen.blit(self.view, (0, 0))
        gap = "-" if math.isnan(row["lead_gap"]) else f"{row['lead_gap']:.0f} m"
        readings = (
            f"{row['time']:.1f} s",
            f"speed {row['speed'] * 3.6:.0f} km/h",
            f"target {row['chosen_speed'] * 3.6:.0f} km/h",
            f"gap ahead {gap}",
            f"off centre {row['lateral_error']:+.2f} m",
            row["reason"],
        )
        for reading, left in zip(readings, (20, 130, 320, 520, 740, 970)):
            self.screen.blit(self.font.render(reading, True, TEXT_COLOR),
                             (left, ROAD_SIZE[1] + 20))
        pygame.display.flip()
        self.clock.tick(round(1 / STEP))

    def _outline(self, state: TrafficState) -> list[tuple[int, int]]:
        cos, sin = math.cos(state.heading), math.sin(state.heading)
        corners = [(along * CAR_LENGTH / 2, across * CAR_WIDTH / 2)
                   for along, across in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        return [self.view.pos2pix(state.x + cos * a - sin * b, -(state.y + sin * a + cos * b))
                for a, b in corners]

    @staticmethod
    def _place(car: Vehicle, x: float, y: float, heading: float) -> None:
        car.position = np.array([x, -y])  # back to HighwayEnv's axes
        car.heading = -heading

    def close(self) -> None:
        pygame.quit()
