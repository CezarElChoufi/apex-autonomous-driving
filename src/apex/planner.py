"""The traffic-aware driver: decides which lane to use, how fast to go, and when to brake.

Each step runs four stages:

1. World model   who is ahead of and behind us in every lane (`apex.world`).
2. Behaviour     keep the lane, change lane, or give up a change that became unsafe.
3. Planning      a smooth path between lanes, and an acceleration that keeps distance.
4. Safety layer  checks the result against physics and brakes harder if it must.

The safety layer comes last so that a mistake in an earlier stage cannot bypass it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from apex.driver import BaselineDriver, part_ahead
from apex.interfaces import CAR_LENGTH, STEP, Command, Decision, Observation
from apex.world import LaneView, Neighbour, view_lanes


@dataclass
class LaneChange:
    """A move from one sideways position to another, in lane numbers (0.5 is on the line)."""

    start: float
    goal: int
    distance: float  # m of driving the move is spread over
    travelled: float = 0.0

    def lane_position(self, ahead: float | np.ndarray = 0.0):
        """Planned sideways position after another `ahead` metres."""
        done = np.clip((self.travelled + ahead) / self.distance, 0.0, 1.0)
        # This curve starts and ends with no sideways speed or acceleration.
        smooth = done**3 * (10 - 15 * done + 6 * done**2)
        return self.start + (self.goal - self.start) * smooth


class DistanceKeeper:
    """Follow the car ahead at a time gap: the faster we go, the more room we leave."""

    STANDSTILL_GAP = 4.0  # m
    TIME_GAP = 1.5  # s
    GAP_GAIN = 0.12  # m/s^2 per metre of gap error
    SPEED_GAIN = 0.8  # m/s^2 per m/s of speed difference
    MAX_BRAKING = 3.0

    def acceleration(self, speed: float, lead: Neighbour) -> float:
        wanted_gap = self.STANDSTILL_GAP + self.TIME_GAP * speed
        response = (self.GAP_GAIN * (lead.gap - wanted_gap)
                    + self.SPEED_GAIN * (lead.speed - speed))
        return max(response, -self.MAX_BRAKING)


class GapFinder:
    """Choose a gap in the lane we must join, and drive to line up with it.

    Think of the other lane as a moving belt. In its frame each gap stands still, and we
    move forwards or backwards until we are beside the gap we can reach soonest.
    """

    CLEARANCE = 4.0  # m, plus TIME_GAP seconds of driving, to the cars around the gap
    TIME_GAP = 0.5
    DROP_BACK = 5.0  # m/s slower than the lane that we are willing to drive
    POSITION_GAIN = 0.15
    SPEED_GAIN = 0.9
    MAX_BRAKING = 2.5

    def acceleration(self, speed: float, top_speed: float, lane: LaneView) -> float:
        """The most we should accelerate to end up beside the best gap."""
        best_time, best = math.inf, math.inf
        cars = lane.vehicles
        for front, rear in zip([None, *cars], [*cars, None]):
            lane_speed = min(top_speed, (front or rear).speed) if cars else top_speed
            clearance = CAR_LENGTH + self.CLEARANCE + self.TIME_GAP * lane_speed
            low = rear.position + clearance if rear else -math.inf
            high = front.position - clearance if front else math.inf
            if low > high:
                continue  # too small to fit into
            distance = min(max(0.0, low), high)  # to the nearest suitable spot
            catching_up = top_speed - lane_speed + 0.5 if distance > 0 else self.DROP_BACK
            time = abs(distance) / catching_up
            if time < best_time:
                best_time = time
                best = (self.POSITION_GAIN * distance + self.SPEED_GAIN * (lane_speed - speed))
        return max(best, -self.MAX_BRAKING)


class SafetyLayer:
    """Emergency braking: takes over when comfortable braking would not be enough."""

    MARGIN = 2.5  # m to keep from the car ahead
    REACTION_TIME = 0.35  # s, covering the brakes' delay
    TRIGGER = 3.2  # m/s^2 of needed braking that counts as an emergency
    EXTRA = 1.2  # brake this much harder than the calculation asks
    TOO_CLOSE = 1.0  # m; below this, fall back until there is room again
    FALL_BACK = 3.0  # m/s slower than the other car
    MAX_BRAKING = 8.0

    def needed_braking(self, speed: float, lead: Neighbour) -> float:
        """Constant braking that just avoids a collision, given what the lead is doing."""
        if lead.gap < self.TOO_CLOSE and speed > max(0.0, lead.speed - self.FALL_BACK):
            return self.MAX_BRAKING
        room = lead.gap - self.MARGIN - self.REACTION_TIME * max(0.0, speed - lead.speed)
        needed = 0.0
        if speed > lead.speed:  # if the lead keeps its speed
            needed = (speed - lead.speed) ** 2 / (2 * max(room, 0.1))
        if lead.acceleration < -0.5:  # if the lead keeps braking until it stops
            lead_stops_after = lead.speed**2 / (2 * -lead.acceleration)
            room = lead.gap - self.MARGIN - self.REACTION_TIME * speed + lead_stops_after
            needed = max(needed, speed**2 / (2 * max(room, 0.1)))
        return needed

    def limit(self, speed: float, leads: list[Neighbour]) -> float | None:
        """The emergency acceleration to use, or None when all is well."""
        needed = max((self.needed_braking(speed, lead) for lead in leads), default=0.0)
        if needed < self.TRIGGER:
            return None
        return -min(self.EXTRA * needed, self.MAX_BRAKING)


class TrafficDriver:
    CHANGE_TIME = 4.0  # s for a lane change
    SHORTEST_CHANGE_TIME = 3.0  # s when our lane is about to end
    MIN_CHANGE_DISTANCE = 20.0  # m
    PAUSE = 2.0  # s between lane changes
    WORTHWHILE = 1.5  # m/s of extra speed that justifies overtaking
    TIME_TO_MOVE_IN = 2.0  # s before our car is fully in the way in the new lane
    GENTLE_BRAKING = 0.7  # m/s^2 that a lane change may ask of anybody
    LANE_END_NOTICE = 400.0  # m ahead of a lane's end at which we must leave it
    LANE_END_BRAKING = 2.0  # m/s^2
    LANE_END_MARGIN = 10.0  # m to spare when a lane change must be finished

    def __init__(self, wheelbase: float, may_change_lanes: bool = True):
        self.basics = BaselineDriver(wheelbase)
        self.distance_keeper = DistanceKeeper()
        self.gap_finder = GapFinder()
        self.safety = SafetyLayer()
        self.may_change_lanes = may_change_lanes
        self.lane: int | None = None  # the lane we are in or moving to
        self.change: LaneChange | None = None
        self.since_change = 0.0  # also makes us look around before the first change

    def decide(self, observation: Observation) -> Decision:
        speed = observation.speed
        lanes = view_lanes(observation)
        if self.lane is None:
            self.lane = observation.lane_index
        self._advance_change(speed)
        must_leave = lanes[self.lane].remaining < self.LANE_END_NOTICE
        if self.may_change_lanes:
            self._choose_lane(observation, lanes, must_leave)
            must_leave = must_leave and self.change is None

        path = self._path(observation)
        bend_limit = self.basics.steering_speed_limit(path)
        chosen, reason = min((observation.target_speed, "cruising"),
                             (bend_limit, "slowing for bend"))
        if must_leave:
            # Stop early enough to still have room for a lane change from standstill.
            stopping = math.sqrt(2 * self.LANE_END_BRAKING * max(
                0.0, self._room_for_change(lanes) - self.MIN_CHANGE_DISTANCE - 5.0))
            chosen, reason = min((chosen, reason), (stopping, "lane is ending"))

        leads = self._leads_to_follow(speed, lanes)
        at_most = min((self.distance_keeper.acceleration(speed, lead) for lead in leads),
                      default=math.inf)
        if must_leave and self.lane > 0:
            at_most = min(at_most, self.gap_finder.acceleration(
                speed, observation.target_speed, lanes[self.lane - 1]))
        acceleration = self.basics.speed.accelerate(speed, chosen, at_most)
        if acceleration == at_most:
            reason = "following"
            chosen = min([chosen, *(lead.speed for lead in leads)])
        if must_leave and self.may_change_lanes:
            reason = "looking for a gap"
        if self.change:
            reason = "moving left" if self.change.goal < self.change.start else "moving right"

        emergency = self.safety.limit(speed, self._leads_in_our_way(lanes))
        if emergency is not None and emergency < acceleration:
            acceleration, reason = emergency, "emergency brake"
        steering = self.basics.steering.steer(path, speed)
        lead = lanes[self.lane].lead
        return Decision(Command(acceleration, steering), chosen, reason,
                        lead.gap if lead else math.nan)

    # Behaviour

    def _advance_change(self, speed: float) -> None:
        self.since_change += STEP
        if self.change:
            self.change.travelled += speed * STEP
            if self.change.travelled >= self.change.distance:
                self.change = None
                self.since_change = 0.0

    def _choose_lane(self, observation: Observation, lanes, must_leave: bool) -> None:
        speed, target = observation.speed, observation.target_speed
        if self.change:
            self._give_up_if_unsafe(speed, lanes)
            return
        if must_leave:
            left, room = self.lane - 1, self._room_for_change(lanes)
            enough = room >= max(self.MIN_CHANGE_DISTANCE, self.SHORTEST_CHANGE_TIME * speed)
            looked = self.since_change >= self.PAUSE / 2
            if left >= 0 and looked and enough and self._is_safe(speed, lanes[left], hurry=True):
                self._start_change(left, speed, at_most=room)
            return
        if self.since_change < self.PAUSE:
            return
        here = self._possible_speed(lanes[self.lane], speed, target, seconds=4.0)
        left, right = self.lane - 1, self.lane + 1
        if left >= 0 and self._is_safe(speed, lanes[left]):
            there = self._possible_speed(lanes[left], speed, target, seconds=4.0)
            if there > here + self.WORTHWHILE:
                self._start_change(left, speed)
                return
        # Keep right except to overtake, but only if we would not have to come back soon.
        if right < len(lanes) and self._is_safe(speed, lanes[right]):
            there = self._possible_speed(lanes[right], speed, target, seconds=8.0)
            if there >= target - 0.5 and lanes[right].remaining == math.inf:
                self._start_change(right, speed)

    def _room_for_change(self, lanes) -> float:
        return lanes[self.lane].remaining - self.LANE_END_MARGIN

    def _start_change(self, goal: int, speed: float, start: float | None = None,
                      at_most: float = math.inf) -> None:
        distance = min(at_most, max(self.MIN_CHANGE_DISTANCE, self.CHANGE_TIME * speed))
        self.change = LaneChange(self.lane if start is None else start, goal, distance)
        self.lane = goal

    @staticmethod
    def _possible_speed(lane: LaneView, speed: float, target: float, seconds: float) -> float:
        """How fast a lane lets us go, looking `seconds` of driving ahead."""
        if lane.lead and lane.lead.gap < 10.0 + seconds * speed:
            return min(target, lane.lead.speed)
        return target

    def _is_safe(self, speed: float, lane: LaneView, hurry: bool = False) -> bool:
        """Is there room to move over without anybody having to brake hard?"""
        time_gap = 0.5 if hurry else 0.8
        gentle = 2 * self.GENTLE_BRAKING if hurry else self.GENTLE_BRAKING
        for neighbour, rear_speed, front_speed in (
                (lane.lead, speed, lane.lead and lane.lead.speed),
                (lane.follower, lane.follower and lane.follower.speed, speed)):
            if neighbour is None:
                continue
            closing = max(0.0, rear_speed - front_speed)
            gap = neighbour.gap - self.TIME_TO_MOVE_IN * closing  # once we have moved in
            room = gap - 4.0
            if room < time_gap * rear_speed or closing**2 / (2 * room) > gentle:
                return False
        return True

    def _give_up_if_unsafe(self, speed: float, lanes) -> None:
        """Go back if somebody appears beside us before we have crossed the line."""
        position = self.change.lane_position()
        origin = round(self.change.start)
        if origin == self.change.goal or abs(position - origin) > 0.3:
            return
        follower, lead = lanes[self.change.goal].follower, lanes[self.change.goal].lead
        danger = (follower and follower.gap < 2.0 + 1.5 * max(0.0, follower.speed - speed)
                  or lead and lead.gap < 2.0 + 1.5 * max(0.0, speed - lead.speed))
        if danger:
            self._start_change(origin, speed, start=float(position))

    # Planning

    def _path(self, observation: Observation) -> np.ndarray:
        """Points to drive through: the lane centre, or a blend of two during a change."""
        if self.change is None:
            return part_ahead(observation.lanes[self.lane].points)
        points = np.array([lane.points for lane in observation.lanes])
        first = int(np.argmin(np.hypot(*points[observation.lane_index].T)))
        points = points[:, first:]
        steps = np.linalg.norm(np.diff(points[self.lane], axis=0), axis=1)
        # Measured from the car itself, which is rarely exactly beside the first point.
        ahead = points[self.lane, 0, 0] + np.concatenate([[0.0], np.cumsum(steps)])
        position = np.clip(self.change.lane_position(ahead), 0, len(points) - 1)
        left = np.minimum(position.astype(int), max(0, len(points) - 2))
        share = (position - left)[:, None]
        index = np.arange(len(ahead))
        right = np.minimum(left + 1, len(points) - 1)
        return (1 - share) * points[left, index] + share * points[right, index]

    def _leads_in_our_way(self, lanes) -> list[Neighbour]:
        """Cars ahead in every lane our body is in, and in the lane we are moving to."""
        return [lane.lead for i, lane in enumerate(lanes)
                if lane.lead and (i == self.lane or lane.occupied_by_us)]

    def _leads_to_follow(self, speed: float, lanes) -> list[Neighbour]:
        """As above, but without a car we are about to clear by changing lanes.

        Braking for that car would surprise whoever is behind us in the new lane. The
        safety layer still watches it.
        """
        ours = lanes[self.lane].lead
        return [lead for lead in self._leads_in_our_way(lanes) if lead is ours
                or lead.gap - self.TIME_TO_MOVE_IN * max(0.0, speed - lead.speed) < 4.0]


def make_follower(wheelbase: float) -> TrafficDriver:
    """The traffic driver without lane changes, to measure what lane changes add."""
    return TrafficDriver(wheelbase, may_change_lanes=False)
