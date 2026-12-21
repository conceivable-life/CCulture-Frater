from dataclasses import dataclass
from time import perf_counter


def position_at_time(elapsed: float, start: float, end: float,
                     velocity: float, acceleration: float) -> float:
    """
    Position of an axis `elapsed` seconds after it was told to move from `start` to `end`,
    assuming it follows the usual motion profile:

      trapezoidal: accelerates at `acceleration` up to `velocity`, cruises, then decelerates
      triangular:  if the move is too short to reach `velocity`, accelerates for half the
                   distance and decelerates for the other half

    Before the move (elapsed <= 0) it returns start; after it ends, end.
    Same units throughout (e.g. mm, mm/s, mm/s^2).
    """
    distance = abs(end - start)
    direction = 1 if end >= start else -1
    if distance == 0:
        return end

    accel_time = velocity / acceleration
    accel_distance = 0.5 * acceleration * accel_time ** 2

    # Triangular profile: never reaches `velocity`
    if 2 * accel_distance > distance:
        accel_time = (distance / acceleration) ** 0.5
        accel_distance = distance / 2
        velocity = acceleration * accel_time

    cruise_time = (distance - 2 * accel_distance) / velocity
    total_time = 2 * accel_time + cruise_time
    t = min(max(0.0, elapsed), total_time)

    if t <= accel_time:                                   # accelerating
        travelled = 0.5 * acceleration * t ** 2
    elif t <= accel_time + cruise_time:                   # cruising
        travelled = accel_distance + velocity * (t - accel_time)
    else:                                                 # decelerating
        travelled = distance - 0.5 * acceleration * (total_time - t) ** 2

    return start + direction * travelled


@dataclass
class Sweep:
    """
    One continuous move of an axis, used to turn the timestamp of a frame grabbed during
    the move into the position the axis was at when it was grabbed.

    Used by the autofocus (to find where the best-focused frame was taken) and by the
    focal plane slicing (to know the Z of every saved slice).

    Usage:
        sweep = Sweep(start=12.36, end=11.76, velocity=0.15, acceleration=1)
        sweep.begin()                 # right before sending the move command
        motor.move(...)               # frames are timestamped while it moves
        z = sweep.position_at(frame_timestamp)

    The timestamps must come from the same clock as start_time. begin() uses
    time.perf_counter(); to use another clock, set start_time yourself.
    """
    start: float
    end: float
    velocity: float
    acceleration: float
    start_time: float | None = None

    def begin(self, now: float | None = None) -> "Sweep":
        """Marks when the move starts (now, or the given time). Returns itself."""
        self.start_time = perf_counter() if now is None else now
        return self

    @property
    def duration(self) -> float:
        """Seconds the move takes, from the motion profile."""
        distance = abs(self.end - self.start)
        accel_time = self.velocity / self.acceleration
        if self.acceleration * accel_time ** 2 > distance:              # triangular
            return 2 * (distance / self.acceleration) ** 0.5
        return 2 * accel_time + (distance - self.acceleration * accel_time ** 2) / self.velocity

    def position_at(self, timestamp: float) -> float:
        """Position of the axis at `timestamp` (same clock as start_time)."""
        if self.start_time is None:
            raise RuntimeError("Sweep.begin() was not called, so the start time is unknown")
        return position_at_time(timestamp - self.start_time, self.start, self.end,
                                self.velocity, self.acceleration)


class Dish:

    """
    Represents an incubator dish with 12 wells.

    It calculates the positions of the wells based on a given origin point.
    The origin is well 4. The wells are arranged in a specific order
    based on the manual layout.
    
    Args:
        origin_position (list): The origin point [x, y] of well 1 (nominal).
        spacing (float): The spacing between wells in mm.
        focus_position (float): Z (mm) where this dish is in focus (default focus of the routines).
    """

    def __init__(self, origin_well_position: list, spacing: float, focus_position: float = None):

        self.origin_well_position = origin_well_position
        self.focus_position = focus_position
        self.layout = [
            [2, 0], [1, 0], [3, 1], [2, 1],
            [1, 1], [0, 1], [3, 2], [2, 2],
            [1, 2], [0, 2], [2, 3], [1, 3]
        ]
        self.spacing = spacing
        self.origin_row, self.origin_col = self.layout[0] # Well number 1 in dish is origin
        self.well = self._calculate_positions()
        self.number_of_wells = len(self.layout)

    def _calculate_positions(self) -> list:
        """
        Calculates the absolute positions of the wells based on the origin.

        Returns:
            list: List of (x, y) positions for each well.
        """
        origin_x, origin_y = self.origin_well_position
        wells = []

        for row, col in self.layout:
            dx = col - self.origin_col
            dy = row - self.origin_row

            x = origin_x - dx * self.spacing
            y = origin_y + dy * self.spacing

            wells.append((x, y))

        return wells
    
    def calibrate_wells(self, new_origin: tuple) -> None:
        """
        Recalculates the positions of the wells based on a new origin and index.
        
        Args:
            new_origin (tuple): The new origin point [x, y] of well 1 (nominal).
        """
        self.origin_well_position = new_origin
        self.well = self._calculate_positions()