"""Perception: turn late, noisy and incomplete sensor readings into a stable picture.

Three parts work together:

* Odometry adds up our own speed and rotation, so that readings taken a moment ago can
  be placed correctly although we have moved since.
* The tracker follows each car with a Kalman filter: predict where it should be now,
  compare with what was measured, and settle in between according to how trustworthy
  each is. This also yields speeds and accelerations, bridges missed detections, and
  exposes false alarms, which do not move like cars.
* The lane map averages successive views of the lanes and bridges lost markings.

Nothing here uses the simulator's true state.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from apex.interfaces import STEP, DetectedVehicle, Lane, Observation
from apex.sensors import Detection, OwnMotion, SensorFrame, SensorQuality
from apex.world import nearest_on


class Odometry:
    """Our position and heading relative to where we started, and a short history."""

    SPEED_TRUST = 0.1  # share of each speedometer reading used to correct the estimate

    def __init__(self, wheelbase: float, reverses: bool = False):
        self.wheelbase = wheelbase
        self.slowest = -math.inf if reverses else 0.0
        self.speed: float | None = None
        self.position = np.zeros(2)
        self.heading = 0.0
        self.sideways = 0.0
        self.history: deque = deque(maxlen=20)

    def update(self, motion: OwnMotion) -> None:
        if self.speed is None:
            self.speed = motion.speed
        else:
            predicted = self.speed + motion.acceleration * STEP
            self.position = self.position + self.velocity * STEP
            self.heading += motion.yaw_rate * STEP
            self.speed = max(self.slowest,
                             predicted + self.SPEED_TRUST * (motion.speed - predicted))
        # While turning, the middle of the car also moves slightly sideways.
        self.sideways = motion.yaw_rate * self.wheelbase / 2
        self.history.append((self.position, self.heading, self.velocity))

    @property
    def velocity(self) -> np.ndarray:
        return rotation(self.heading) @ (self.speed, self.sideways)

    def at(self, steps_ago: int):
        """(position, heading, velocity) a few steps ago."""
        return self.history[-1 - min(steps_ago, len(self.history) - 1)]


def rotation(angle: float) -> np.ndarray:
    cos, sin = math.cos(angle), math.sin(angle)
    return np.array([[cos, -sin], [sin, cos]])


class Tracker:
    """One Kalman filter per car. Each estimates position, velocity and acceleration.

    All cars are handled together in arrays: `state` is (cars, 6) with x, y, their
    velocities and their accelerations; `covariance` says how uncertain each is.
    """

    CONFIRM_AFTER = 3  # matching detections before a track is believed
    GIVE_UP_AFTER = 14  # steps without a detection
    GATE = 16.0  # squared "number of standard deviations" at which a match is refused
    TOO_CLOSE = 3.0  # m; two cars cannot be this close, so it is not a new one
    UNKNOWN_SPEED = 8.0  # m/s by which a new car may differ from what we assume
    JERK_ACROSS = 3.0
    ACCELERATION_FADES = 1.0  # s; braking and accelerating do not last for ever

    def __init__(self, reflection_drift: float, jerk: float = 30.0,
                 jerk_across: float = JERK_ACROSS, confirm_after: int = CONFIRM_AFTER):
        self.reflection_drift = reflection_drift  # m along a car's body, see SensorQuality
        self.jerk = jerk  # how abruptly we let cars change their acceleration
        self.jerk_across = jerk_across  # and how abruptly they may swerve
        self.confirm_after = confirm_after
        self.state = np.zeros((0, 6))
        self.covariance = np.zeros((0, 6, 6))
        self.ids = np.zeros(0, int)
        self.hits = np.zeros(0, int)
        self.missed = np.zeros(0, int)
        self.next_id = 1
        t, fade = STEP, math.exp(-STEP / self.ACCELERATION_FADES)
        self.motion = np.eye(6)
        self.motion[0, 2] = self.motion[1, 3] = t
        self.motion[0, 4] = self.motion[1, 5] = t**2 / 2
        self.motion[2, 4] = self.motion[3, 5] = t
        self.motion[4, 4] = self.motion[5, 5] = fade
        self.spread = np.array([[t**5 / 20, t**4 / 8, t**3 / 6],
                                [t**4 / 8, t**3 / 3, t**2 / 2],
                                [t**3 / 6, t**2 / 2, t]])

    def update(self, detections: tuple[Detection, ...], position: np.ndarray, heading: float,
               velocity: np.ndarray) -> None:
        """Advance one step and use detections made from the given pose."""
        self._predict()
        angles = np.array([d.angle for d in detections]) + heading
        distance = np.array([d.distance for d in detections])
        towards = np.column_stack([np.cos(angles), np.sin(angles)]).reshape(-1, 2)
        # What is measured: where the car is, and how fast it moves along our line of sight.
        measured = np.column_stack([
            position + distance[:, None] * towards,
            np.array([d.closing for d in detections]) + towards @ velocity]).reshape(-1, 3)
        noise = self._noise(detections, towards, heading)
        view = np.zeros((len(detections), 3, 6))
        view[:, 0, 0] = view[:, 1, 1] = 1.0
        view[:, 2, 2:4] = towards

        sure = np.array([d.sure for d in detections], bool)
        tracks, found = self._match(measured, noise, view, sure)
        self._correct(tracks, measured[found], noise[found], view[found])
        self.missed += 1
        self.missed[tracks] = 0
        self.hits[tracks] += 1
        unused = np.setdiff1d(np.flatnonzero(sure), found)
        self._start(measured[unused], towards[unused], noise[unused], velocity)
        keep = self.missed < np.where(self.confirmed, self.GIVE_UP_AFTER, self.confirm_after)
        self._select(keep)

    @property
    def confirmed(self) -> np.ndarray:
        return self.hits >= self.confirm_after

    def predicted(self, seconds: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ids, states and velocity covariances of the believed tracks, moved forward in time."""
        state = self.state[self.confirmed].copy()
        state[:, 0:2] += state[:, 2:4] * seconds + state[:, 4:6] * seconds**2 / 2
        state[:, 2:4] += state[:, 4:6] * seconds
        return self.ids[self.confirmed], state, self.covariance[self.confirmed][:, 2:4, 2:4]

    def _predict(self) -> None:
        self.state = self.state @ self.motion.T
        along = _directions(self.state[:, 2:4])
        across = np.column_stack([-along[:, 1], along[:, 0]])
        jerk = (self.jerk * along[:, :, None] * along[:, None, :]
                + self.jerk_across * across[:, :, None] * across[:, None, :])
        added = np.einsum("ij,nkl->nikjl", self.spread, jerk).reshape(-1, 6, 6)
        self.covariance = self.motion @ self.covariance @ self.motion.T + added

    def _noise(self, detections: tuple[Detection, ...], towards: np.ndarray,
               heading: float) -> np.ndarray:
        """Uncertainty of each detection along and across the line of sight, and along the road."""
        distance_error, sideways_error, closing_error = np.array(
            [(d.distance_error, d.distance * d.angle_error, d.closing_error)
             for d in detections]).reshape(-1, 3).T
        across = np.column_stack([-towards[:, 1], towards[:, 0]])
        road = np.array([math.cos(heading), math.sin(heading)])
        noise = np.zeros((len(detections), 3, 3))
        noise[:, :2, :2] = (
            (distance_error**2)[:, None, None] * towards[:, :, None] * towards[:, None, :]
            + (sideways_error**2)[:, None, None] * across[:, :, None] * across[:, None, :]
            + self.reflection_drift**2 * np.outer(road, road))
        noise[:, 2, 2] = closing_error**2
        return noise

    def _match(self, measured, noise, view, sure) -> tuple[np.ndarray, np.ndarray]:
        """Pair tracks with detections, best fit first.

        Unsure detections come last, and only for cars that we already believe in. (This idea
        is known as ByteTrack.) Without them, a car that the camera recognises badly for two
        seconds would be forgotten although it is right in front of us.
        """
        if not len(self.state) or not len(measured):
            return np.zeros(0, int), np.zeros(0, int)
        surprise = measured[None] - np.einsum("mij,nj->nmi", view, self.state)
        expected = np.einsum("mij,njk,mlk->nmil", view, self.covariance, view) + noise[None]
        fit = np.einsum("nmi,nmi->nm", surprise,
                        np.linalg.solve(expected, surprise[..., None])[..., 0])
        fit = fit + 4.0 * ~self.confirmed[:, None]  # prefer tracks we already believe
        unsure = np.where(self.confirmed[:, None] & ~sure, fit, np.inf)
        fit[:, ~sure] = np.inf
        pairs = []
        for candidates in (fit, unsure):
            candidates[[track for track, _ in pairs], :] = np.inf
            while (best := np.unravel_index(np.argmin(candidates), fit.shape)) and (
                    candidates[best] < self.GATE):
                pairs.append(best)
                candidates[best[0], :] = candidates[:, best[1]] = np.inf
        tracks, found = np.array(pairs, int).reshape(-1, 2).T
        return tracks, found

    def _correct(self, tracks, measured, noise, view) -> None:
        covariance = self.covariance[tracks]
        expected = view @ covariance @ view.transpose(0, 2, 1) + noise
        gain = np.linalg.solve(expected, view @ covariance).transpose(0, 2, 1)
        surprise = measured - np.einsum("nij,nj->ni", view, self.state[tracks])
        self.state[tracks] += np.einsum("nij,nj->ni", gain, surprise)
        covariance = covariance - gain @ view @ covariance
        self.covariance[tracks] = (covariance + covariance.transpose(0, 2, 1)) / 2

    def _start(self, measured, towards, noise, own_velocity) -> None:
        """Begin tentative tracks. At most the speed along the line of sight is known."""
        if len(self.state) and len(measured):
            distance = np.linalg.norm(measured[:, None, :2] - self.state[None, :, :2], axis=2)
            new = distance.min(axis=1) > self.TOO_CLOSE
            measured, towards, noise = measured[new], towards[new], noise[new]
        count = len(measured)
        if not count:
            return
        # Until we know better, assume it moves like us apart from what was measured.
        velocity = own_velocity + (measured[:, 2] - towards @ own_velocity)[:, None] * towards
        across = np.column_stack([-towards[:, 1], towards[:, 0]])
        covariance = np.zeros((count, 6, 6))
        covariance[:, :2, :2] = noise[:, :2, :2]
        unknown = self.UNKNOWN_SPEED**2
        along = np.minimum(noise[:, 2, 2], unknown)[:, None, None]
        covariance[:, 2:4, 2:4] = (along * towards[:, :, None] * towards[:, None, :]
                                   + unknown * across[:, :, None] * across[:, None, :])
        covariance[:, 4, 4] = covariance[:, 5, 5] = 2.0**2
        self.state = np.vstack([self.state, np.hstack(
            [measured[:, :2], velocity, np.zeros((count, 2))])])
        self.covariance = np.concatenate([self.covariance, covariance])
        self.ids = np.append(self.ids, np.arange(self.next_id, self.next_id + count))
        self.next_id += count
        self.hits = np.append(self.hits, np.ones(count, int))
        self.missed = np.append(self.missed, np.zeros(count, int))

    def _select(self, keep: np.ndarray) -> None:
        for name in ("state", "covariance", "ids", "hits", "missed"):
            setattr(self, name, getattr(self, name)[keep])


def _directions(velocity: np.ndarray) -> np.ndarray:
    speed = np.linalg.norm(velocity, axis=1)
    return np.where(speed[:, None] > 0.5, velocity / np.maximum(speed, 0.5)[:, None], (1.0, 0.0))


class LaneMap:
    """Lane centre lines in fixed coordinates, averaged over successive views."""

    TRUST = 0.2  # share of each new view that is used

    def __init__(self):
        self.lines: list[np.ndarray] = []
        self.remaining: list[float] = []

    def update(self, lanes: tuple[Lane, ...], position: np.ndarray, heading: float) -> None:
        turn = rotation(heading)
        lines, remaining = [], []
        for i, lane in enumerate(lanes):
            seen = lane.points @ turn.T + position
            if i < len(self.lines):
                known, along = nearest_on(self.lines[i], seen, in_order=True)
                correction = (1 - self.TRUST) * (known - seen)
                # Points that have only just come into view have nothing to be averaged with.
                # Shift them like their neighbours, or the join would look like a bend.
                old = np.flatnonzero((along > 0.0) & (along < len(self.lines[i]) - 1))
                if len(old):
                    seen = seen + correction[np.clip(np.arange(len(seen)), old[0], old[-1])]
                lane_end = self.remaining[i] + self.TRUST * (lane.remaining - self.remaining[i])
            else:
                lane_end = lane.remaining
            lines.append(seen)
            remaining.append(lane.remaining if math.isinf(lane.remaining) else lane_end)
        self.lines, self.remaining = lines, remaining

    def advance(self, distance: float) -> None:
        self.remaining = [remaining - distance for remaining in self.remaining]


class Surroundings:
    """Odometry and tracker together: where the other cars are, seen from our moving car.

    Used for the simulated sensors as well as for recorded real ones.
    """

    def __init__(self, wheelbase: float, tracker: Tracker):
        self.odometry = Odometry(wheelbase)
        self.tracker = tracker

    def move(self, motion: OwnMotion) -> None:
        """Call once per step, before `measure`."""
        self.odometry.update(motion)

    def measure(self, detections: tuple[Detection, ...], age: int = 0) -> None:
        """Use detections that were made `age` steps ago."""
        self.tracker.update(detections, *self.odometry.at(age))

    def vehicles(self, age: int = 0) -> tuple[DetectedVehicle, ...]:
        """The tracked cars now, given that the last detections were `age` steps old."""
        to_car = rotation(self.odometry.heading)  # as row vectors: world -> car
        ids, state, uncertainty = self.tracker.predicted(age * STEP)
        positions = (state[:, 0:2] - self.odometry.position) @ to_car
        velocities = state[:, 2:4] @ to_car
        braking = np.sum(state[:, 4:6] * _directions(state[:, 2:4]), axis=1)
        across = to_car[:, 1]
        unsure = np.sqrt(np.einsum("i,nij,j->n", across, uncertainty, across))
        return tuple(
            DetectedVehicle(int(id), float(x), float(y), float(vx), float(vy), float(a), float(u))
            for id, (x, y), (vx, vy), a, u in zip(ids, positions, velocities, braking, unsure))


class Perception:
    """The full pipeline: sensor readings in, the driver's Observation out."""

    def __init__(self, quality: SensorQuality, wheelbase: float, **tracking):
        """`tracking` adjusts the tracker to a particular sensor, see `Tracker`."""
        self.surroundings = Surroundings(
            wheelbase, Tracker(quality.reflection_drift, **tracking))
        self.lane_map = LaneMap()
        self.step = -1
        self.last_frame = -1

    def update(self, frame: SensorFrame, motion: OwnMotion, target_speed: float) -> Observation:
        self.step += 1
        self.surroundings.move(motion)
        odometry = self.surroundings.odometry
        self.lane_map.advance(odometry.speed * STEP)
        age = self.step - frame.number
        if frame.number > self.last_frame:
            self.last_frame = frame.number
            self.surroundings.measure(frame.detections, age)
            if frame.lanes is not None:
                position, heading, _ = odometry.at(age)
                self.lane_map.update(frame.lanes, position, heading)

        to_car = rotation(odometry.heading)
        lanes = tuple(Lane((line - odometry.position) @ to_car, remaining)
                      for line, remaining in zip(self.lane_map.lines, self.lane_map.remaining))
        return Observation(odometry.speed, target_speed, lanes, lane_beside(lanes),
                           self.surroundings.vehicles(age))


class RawPerception:
    """No tracking at all: believe the newest reading. For comparison only."""

    def __init__(self, quality: SensorQuality, wheelbase: float, **tracking):
        self.lanes: tuple[Lane, ...] = ()

    def update(self, frame: SensorFrame, motion: OwnMotion, target_speed: float) -> Observation:
        self.lanes = frame.lanes or self.lanes
        vehicles = []
        for i, seen in enumerate(frame.detections):
            forward = math.cos(seen.angle)
            speed = motion.speed + (seen.closing / forward if abs(forward) > 0.5 else 0.0)
            vehicles.append(DetectedVehicle(i, seen.distance * forward,
                                            seen.distance * math.sin(seen.angle), speed, 0.0, 0.0))
        return Observation(motion.speed, target_speed, self.lanes, lane_beside(self.lanes),
                           tuple(vehicles))


def lane_beside(lanes: tuple[Lane, ...]) -> int:
    return int(np.argmin([np.min(np.hypot(*lane.points.T)) for lane in lanes]))
