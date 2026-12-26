"""Draw a run on screen. Live runs and replays both draw from telemetry rows."""

from __future__ import annotations

import numpy as np
import pygame
from highway_env.road.graphics import RoadGraphics, WorldSurface
from highway_env.vehicle.graphics import VehicleGraphics
from highway_env.vehicle.kinematics import Vehicle

from apex.interfaces import STEP
from apex.scenario import Scenario
from apex.simulator import RoadPath

ROAD_SIZE = (1100, 440)
PANEL_HEIGHT = 60
PANEL_COLOR = (24, 27, 32)
TEXT_COLOR = (236, 238, 240)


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

    def show(self, row: dict) -> None:
        """Draw one telemetry row, then wait so that playback runs at normal speed."""
        if any(event.type == pygame.QUIT for event in pygame.event.get()):
            raise WindowClosed
        self.car.position = np.array([row["x"], -row["y"]])  # back to HighwayEnv's axes
        self.car.heading = -row["heading"]
        self.car.action["steering"] = -row["steering"]
        self.view.move_display_window_to(self.car.position)
        RoadGraphics.display(self.road, self.view)
        VehicleGraphics.display(self.car, self.view)
        self.screen.fill(PANEL_COLOR)
        self.screen.blit(self.view, (0, 0))
        readings = (
            f"{row['time']:5.1f} s",
            f"speed {row['speed'] * 3.6:3.0f} km/h",
            f"target {row['chosen_speed'] * 3.6:3.0f} km/h",
            f"off centre {row['lateral_error']:+.2f} m",
            f"steering {np.degrees(row['steering']):+.1f} deg",
            row["reason"],
        )
        for i, reading in enumerate(readings):
            text = self.font.render(reading, True, TEXT_COLOR)
            self.screen.blit(text, (20 + i * 182, ROAD_SIZE[1] + 20))
        pygame.display.flip()
        self.clock.tick(round(1 / STEP))

    def close(self) -> None:
        pygame.quit()
