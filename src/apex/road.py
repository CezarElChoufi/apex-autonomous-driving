"""Road geometry: joins a scenario's segments into parallel lanes.

Positions on the road are given as (progress, right): the distance travelled along
the leftmost lane, and the distance to the right of its centre. Coordinates here use
HighwayEnv's axes, where y points right and angles are clockwise.
"""

from __future__ import annotations

import math

import numpy as np
from highway_env.road.lane import CircularLane, LineType, StraightLane
from highway_env.road.road import Road, RoadNetwork

from apex.interfaces import LANE_WIDTH
from apex.scenario import RoadSegment


class RoadPath:
    def __init__(self, segments: tuple[RoadSegment, ...]):
        self.segments = segments
        self.centres = []  # the leftmost lane of each segment
        self.starts = []
        self.length = 0.0
        position, heading = np.zeros(2), 0.0
        for segment in segments:
            lane = self._make_lane(segment, position, heading)
            self.centres.append(lane)
            self.starts.append(self.length)
            self.length += segment.length
            position, heading = lane.position(segment.length, 0), lane.heading_at(segment.length)

    @staticmethod
    def _make_lane(segment: RoadSegment, start: np.ndarray, heading: float):
        if segment.radius is None:
            direction = np.array([math.cos(heading), math.sin(heading)])
            return StraightLane(start, start + segment.length * direction, LANE_WIDTH)
        side = 1 if segment.turn == "right" else -1
        to_centre = side * np.array([-math.sin(heading), math.cos(heading)])
        start_angle = heading - side * math.pi / 2
        return CircularLane(
            start + segment.radius * to_centre, segment.radius, start_angle,
            start_angle + side * segment.length / segment.radius,
            clockwise=side == 1, width=LANE_WIDTH,
        )

    def index_at(self, progress: float) -> int:
        """Which segment a distance falls in. Past either end, the nearest one."""
        return max(0, int(np.searchsorted(self.starts, progress, side="right")) - 1)

    def segment_at(self, progress: float) -> RoadSegment:
        return self.segments[self.index_at(progress)]

    def position(self, progress: float, right: float = 0.0) -> np.ndarray:
        i = self.index_at(progress)
        return self.centres[i].position(progress - self.starts[i], right)

    def heading(self, progress: float) -> float:
        i = self.index_at(progress)
        return self.centres[i].heading_at(progress - self.starts[i])

    def stretch(self, progress: float, right: float) -> float:
        """Metres driven per metre of progress. The outside of a bend is longer."""
        segment = self.segment_at(progress)
        if segment.radius is None:
            return 1.0
        return 1.0 + (right if segment.turn == "left" else -right) / segment.radius

    def lane_end(self, lane: int) -> float:
        """Progress at which a lane stops existing; infinite if it never does."""
        for start, segment in zip(self.starts, self.segments):
            if lane >= segment.lanes:
                return start
        return math.inf

    def locate(self, position: np.ndarray, near: float) -> tuple[float, float]:
        """Return (progress, right) of a position, searching forwards from `near`."""
        i = self.index_at(near)
        while True:
            along, right = self.centres[i].local_coordinates(position)
            if along <= self.centres[i].length or i == len(self.centres) - 1:
                return self.starts[i] + float(along), float(right)
            i += 1

    def lane_points(self, lane: int, stations: np.ndarray) -> np.ndarray:
        return np.array([self.position(station, lane * LANE_WIDTH) for station in stations])

    def build_road(self) -> Road:
        """The HighwayEnv road used for collisions and drawing."""
        network = RoadNetwork()
        for i, (segment, centre) in enumerate(zip(self.segments, self.centres)):
            for lane in range(segment.lanes):
                edges = (LineType.CONTINUOUS if lane == 0 else LineType.NONE,
                         LineType.CONTINUOUS if lane == segment.lanes - 1 else LineType.STRIPED)
                network.add_lane(str(i), str(i + 1), self._drawn_lane(centre, lane, edges))
        return Road(network=network, np_random=np.random.RandomState(0))

    @staticmethod
    def _drawn_lane(centre, lane: int, edges):
        right = lane * LANE_WIDTH
        if isinstance(centre, CircularLane):
            return CircularLane(centre.center, centre.radius - centre.direction * right,
                                centre.start_phase, centre.end_phase, centre.clockwise,
                                LANE_WIDTH, edges)
        return StraightLane(centre.position(0, right), centre.position(centre.length, right),
                            LANE_WIDTH, edges)
