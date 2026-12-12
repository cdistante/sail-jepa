"""Deterministic AIS traffic encounters for controller development."""

from __future__ import annotations

from dataclasses import dataclass
import math

from ._geo import offset_latitude_longitude
from .ais import AISTarget


@dataclass(frozen=True)
class SyntheticAISTarget:
    """A vessel following a constant-course, constant-speed local track."""

    mmsi: int
    name: str
    callsign: str
    ship_type: int
    initial_east_metres: float
    initial_north_metres: float
    speed_metres_per_second: float
    course_degrees: float
    length_metres: float
    beam_metres: float
    destination: str = "SIMULATION"
    heading_degrees: float | None = None

    def __post_init__(self) -> None:
        if not 1_000_000 <= self.mmsi <= 999_999_999:
            raise ValueError("Synthetic AIS MMSI must have 7 to 9 digits.")
        if not self.name.strip() or not self.callsign.strip():
            raise ValueError("Synthetic AIS target name and callsign must not be empty.")
        if not 0 <= self.ship_type <= 99:
            raise ValueError("AIS ship_type must be in [0, 99].")
        if self.speed_metres_per_second < 0.0 or not math.isfinite(self.speed_metres_per_second):
            raise ValueError("Synthetic AIS speed must be finite and non-negative.")
        if self.length_metres <= 0.0 or self.beam_metres <= 0.0:
            raise ValueError("Synthetic AIS dimensions must be positive.")

    def at(
        self,
        origin_latitude: float,
        origin_longitude: float,
        elapsed_seconds: float,
    ) -> AISTarget:
        """Return the target position after elapsed simulation time."""

        if elapsed_seconds < 0.0 or not math.isfinite(elapsed_seconds):
            raise ValueError("elapsed_seconds must be finite and non-negative.")
        course_radians = math.radians(self.course_degrees)
        travelled = self.speed_metres_per_second * elapsed_seconds
        east = self.initial_east_metres + travelled * math.sin(course_radians)
        north = self.initial_north_metres + travelled * math.cos(course_radians)
        latitude, longitude = offset_latitude_longitude(
            origin_latitude,
            origin_longitude,
            east,
            north,
        )
        course = self.course_degrees % 360.0
        return AISTarget(
            mmsi=self.mmsi,
            latitude=float(latitude),
            longitude=float(longitude),
            speed=self.speed_metres_per_second,
            course=course,
            heading=course if self.heading_degrees is None else self.heading_degrees % 360.0,
            name=self.name,
            callsign=self.callsign,
            ship_type=self.ship_type,
            length_metres=self.length_metres,
            beam_metres=self.beam_metres,
            destination=self.destination,
        )


class SyntheticAIS:
    """AIS layer that replays a named set of deterministic traffic encounters.

    Coordinates are anchored to the saildrone's initial position.  The targets
    use elapsed simulation time so that fast, slow, and paused runs produce the
    same encounter geometry.
    """

    _SCENARIOS: dict[str, tuple[SyntheticAISTarget, ...]] = {
        "crossing": (
            SyntheticAISTarget(
                mmsi=999000101,
                name="SIM CROSSING FERRY",
                callsign="SIM101",
                ship_type=60,
                initial_east_metres=90.0,
                initial_north_metres=-400.0,
                speed_metres_per_second=3.5,
                course_degrees=0.0,
                length_metres=55.0,
                beam_metres=12.0,
            ),
        ),
        "head_on": (
            SyntheticAISTarget(
                mmsi=999000102,
                name="SIM HEAD ON CARGO",
                callsign="SIM102",
                ship_type=70,
                initial_east_metres=350.0,
                initial_north_metres=0.0,
                speed_metres_per_second=2.7,
                course_degrees=270.0,
                length_metres=80.0,
                beam_metres=14.0,
            ),
        ),
        "overtaking": (
            SyntheticAISTarget(
                mmsi=999000103,
                name="SIM OVERTAKING TUG",
                callsign="SIM103",
                ship_type=52,
                initial_east_metres=-300.0,
                initial_north_metres=10.0,
                speed_metres_per_second=3.0,
                course_degrees=90.0,
                length_metres=24.0,
                beam_metres=8.0,
            ),
        ),
    }
    _SCENARIOS["mixed"] = (
        *_SCENARIOS["crossing"],
        *_SCENARIOS["head_on"],
        *_SCENARIOS["overtaking"],
    )

    def __init__(self, scenario: str, origin_latitude: float, origin_longitude: float) -> None:
        if scenario not in self._SCENARIOS:
            available = ", ".join(self.available_scenarios())
            raise ValueError(f"Unknown synthetic AIS scenario {scenario!r}; choose: {available}.")
        self.scenario = scenario
        self.origin_latitude = float(origin_latitude)
        self.origin_longitude = float(origin_longitude)
        self._loaded = False

    @classmethod
    def available_scenarios(cls) -> tuple[str, ...]:
        """Return the names accepted by the OpenCPN stream command."""

        return tuple(cls._SCENARIOS)

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def time_mode(self) -> str:
        """Expose the same timing convention as elapsed-time CSV AIS replay."""

        return "elapsed_seconds"

    def load(self) -> "SyntheticAIS":
        """Mark the configured encounter set ready for sampling."""

        self._loaded = True
        return self

    def close(self) -> None:
        self._loaded = False

    def targets(self, when: float | int | None = None) -> list[AISTarget]:
        """Return all scenario vessels at the requested elapsed time."""

        if not self._loaded:
            raise RuntimeError("Synthetic AIS is not loaded. Call load() first.")
        elapsed_seconds = 0.0 if when is None else float(when)
        return [
            target.at(self.origin_latitude, self.origin_longitude, elapsed_seconds)
            for target in self._SCENARIOS[self.scenario]
        ]

    def sample(self, when: float | int | None = None) -> list[AISTarget]:
        """Alias for :meth:`targets`, matching the world-layer interface."""

        return self.targets(when)
