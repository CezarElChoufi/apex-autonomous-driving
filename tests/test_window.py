"""The picture must match the simulation. Uses SDL's invisible "dummy" display."""

import math

import pygame
import pytest

from apex.interfaces import LANE_WIDTH, TrafficState
from apex.runner import execute
from apex.scenario import load_scenario
from apex.window import TRAFFIC_COLOR, Window, WindowClosed


@pytest.fixture
def window(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.quit()
    window = Window(load_scenario("curves"))
    yield window
    window.close()


def has_white_nearby(surface, x, y, reach=4):
    return any(surface.get_at((int(x) + dx, int(y) + dy))[:3] == (255, 255, 255)
               for dx in range(-reach, reach + 1) for dy in range(-reach, reach + 1))


def test_lane_lines_are_drawn_beside_the_car(window):
    rows = execute(load_scenario("curves"), seed=0).rows
    bends = [row for row in rows if abs(row["steering"]) > 0.06]
    for row in [rows[20], bends[0], bends[len(bends) // 2], bends[-1]]:
        window.show(row)
        car = window.view.vec2pix(window.car.position)
        for side in (1, -1):
            away = (side * LANE_WIDTH / 2 - row["lateral_error"]) * window.view.scaling
            x = car[0] - away * math.sin(row["heading"])
            y = car[1] - away * math.cos(row["heading"])
            assert has_white_nearby(window.view, x, y), (row["progress"], side)


def test_other_cars_are_drawn_where_they_are(window):
    row = execute(load_scenario("curves"), seed=0).rows[0]
    window.show(row, (TrafficState(1, row["x"] + 20.0, row["y"] + 4.0, 0.0, 10.0),))
    x, y = window.view.vec2pix(window.car.position)
    scale = window.view.scaling
    assert window.view.get_at((int(x + 20 * scale), int(y - 4 * scale)))[:3] == TRAFFIC_COLOR


def test_closing_the_window_stops_the_run(window):
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    with pytest.raises(WindowClosed):
        execute(load_scenario("curves"), seed=0, window=window)
