"""A window that shows a small piece of the world from above, with cars drawn to scale."""

from __future__ import annotations

import math

import pygame

from apex.car import WHEELBASE, Pose, Rectangle, outline
from apex.interfaces import STEP
from apex.window import PANEL_COLOR, SEEN_COLOR, TEXT_COLOR, WindowClosed

SIZE = (1200, 640)
PANEL = 60
ASPHALT, LINE = (62, 66, 72), (225, 225, 225)
OTHERS, OURS, GLASS, TYRE = (100, 150, 190), (240, 196, 40), (40, 52, 64), (20, 20, 20)


class TopView:
    """`scale` is in pixels per metre, `middle` is the point in the centre of the window."""

    def __init__(self, title: str, scale: float, middle: tuple[float, float]):
        pygame.display.init()
        pygame.font.init()
        pygame.display.set_caption(f"APEX Autonomous - {title}")
        self.screen = pygame.display.set_mode((SIZE[0], SIZE[1] + PANEL))
        self.font = pygame.font.Font(None, 28)
        self.clock = pygame.time.Clock()
        self.scale, self.middle = scale, middle

    def pixel(self, x: float, y: float) -> tuple[float, float]:
        return (SIZE[0] / 2 + (x - self.middle[0]) * self.scale,
                SIZE[1] / 2 - (y - self.middle[1]) * self.scale)

    def shape(self, corners, color, width: int = 0) -> None:
        pygame.draw.polygon(self.screen, color, [self.pixel(*corner) for corner in corners], width)

    def line(self, a, b, color, width: int) -> None:
        pygame.draw.line(self.screen, color, self.pixel(*a), self.pixel(*b), width)

    def car(self, body: Rectangle, color) -> None:
        self.shape(body.corners(), color)
        cos, sin = math.cos(body.heading), math.sin(body.heading)
        for along, length in ((0.55, 0.7), (-1.5, 0.5)):  # windscreen and rear window
            self.shape(Rectangle(body.x + cos * along, body.y + sin * along, body.heading,
                                 length, body.width * 0.8).corners(), GLASS)

    def our_car(self, pose: Pose, steering: float) -> None:
        """Our car with its wheels. `pose` is the middle of the rear axle."""
        for side in (-0.8, 0.8):
            for along, turned in ((0.0, 0.0), (WHEELBASE, steering)):
                x, y = pose.ahead(along)
                self.shape(Rectangle(x - side * math.sin(pose.heading),
                                     y + side * math.cos(pose.heading),
                                     pose.heading + turned, 0.7, 0.35).corners(), TYRE)
        self.car(outline(pose), OURS)

    def believed(self, body: Rectangle) -> None:
        """Outline of where our driver thinks something is."""
        self.shape(body.corners(), SEEN_COLOR, 2)

    @staticmethod
    def check_closed() -> None:
        if any(event.type == pygame.QUIT for event in pygame.event.get()):
            raise WindowClosed

    def finish(self, readings: tuple[tuple[str, int], ...]) -> None:
        """Write the readings (text, position) and wait, so that it runs at normal speed."""
        pygame.draw.rect(self.screen, PANEL_COLOR, (0, SIZE[1], SIZE[0], PANEL))
        for words, left in readings:
            self.screen.blit(self.font.render(words, True, TEXT_COLOR), (left, SIZE[1] + 20))
        pygame.display.flip()
        self.clock.tick(round(1 / STEP))

    @staticmethod
    def close() -> None:
        pygame.quit()
