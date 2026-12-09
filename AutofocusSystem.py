"""
Standard autofocus (no AI), the same behavior as AutofocusSystem.standard_autofocus in
CVIT-New/Components.py:

  1. Move the focus (Z) motor to z_start, fast.
  2. Start a thread that grabs frames, timestamps them and scores their focus.
  3. Sweep Z from z_start to z_end at the given velocity and acceleration.
  4. Stop the thread, plot the scores, smooth them (Gaussian fit) and find the peak time.
  5. Turn that time into a Z position from the motion profile, and move there.

Turning a timestamp into a position (step 5) lives in Utils.Sweep, because the focal plane
slicing uses it too, to know the Z of every saved slice.
"""
from datetime import datetime
from pathlib import Path
from threading import Event, Thread
from time import perf_counter, sleep

import cv2
import numpy as np
from scipy.optimize import curve_fit


import matplotlib
matplotlib.use("Agg")       # no window needed, works from any thread
import matplotlib.pyplot as plt

from Utils import Sweep


PLOT_DIR = Path(__file__).with_name("Autofocus")    # where the focus plots are saved


class AutofocusSystem:
    """
    Args:
        camera (CameraAlvium): camera to grab frames from. It should already be streaming,
            with its ROI set on the specimen if one is wanted.
        z_motor (LinearZaber): focus motor.
        travel_velocity (float): Z speed for the moves that aren't the sweep (mm/s).
        travel_acceleration (float): Z acceleration for those moves (mm/s^2).
    """

    def __init__(self, camera, z_motor, travel_velocity: float = 50.0,
                 travel_acceleration: float = 500.0):
        self._camera = camera
        self._z_motor = z_motor
        self.travel_velocity = travel_velocity
        self.travel_acceleration = travel_acceleration

        self._measurements = []             # (timestamp, score) pairs from the last sweep
        self._stop_frame_grab_event = Event()
        self._roi = None
        self._metric = "laplacian"
        self.last_result = None             # everything about the last autofocus (see standard_autofocus)

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def standard_autofocus(
            self,
            z_start: float,
            z_end: float,
            velocity: float = 1.0,
            acceleration: float = 2.0,
            roi: tuple | None = None,
            metric: str = "laplacian",
            plot: bool = True,
            plot_path: str | Path | None = None,
            show_plot: bool = False,
            ) -> float:
        """
        Sweeps Z from z_start to z_end while scoring frames, then moves to the best focus.

        Args:
            z_start, z_end: sweep limits (mm), e.g. found_z + 0.3 and found_z - 0.3.
            velocity: sweep velocity (mm/s).
            acceleration: sweep acceleration (mm/s^2).
            roi: (x, y, w, h) part of the frame to score, in frame pixels. None = whole
                frame. This crops in software; a camera ROI set beforehand also works.
            metric: "laplacian" (variance of the Laplacian) or "tenengrad" (mean squared
                Sobel gradient, what Components.py used).
            plot: save a plot of the focus curve.
            plot_path: where to save it. None = Autofocus/autofocus_<date_time>.png.
            show_plot: also open the plot in a window (blocks until it is closed).

        Returns:
            The best focus position (mm). The motor is left there.
            self.last_result also has the timestamps, scores, positions and fit.
        """
        if metric not in ("laplacian", "tenengrad"):
            raise ValueError(f"metric must be 'laplacian' or 'tenengrad', not {metric!r}")

        # Reset the measurements and flags
        self._stop_frame_grab_event.clear()
        self._measurements = []
        self._roi = roi
        self._metric = metric

        # Move to the start of the sweep, fast
        print(f"Autofocus: moving to start {z_start:.4f} mm")
        self._z_motor.move_absolute(z_start, velocity=self.travel_velocity,
                                    acceleration=self.travel_acceleration)
        sleep(0.3)

        # Start the focus detection thread
        focus_detection_thread = Thread(target=self._focus_detection_thread, daemon=True)
        focus_detection_thread.start()

        # Sweep. The start time is taken right before the move command, so every frame's
        # timestamp can be turned into a position with the motion profile
        sweep = Sweep(start=z_start, end=z_end, velocity=velocity, acceleration=acceleration)
        print(f"Autofocus: sweeping to {z_end:.4f} mm at {velocity} mm/s, {acceleration} mm/s^2 "
              f"({sweep.duration:.2f} s)")
        sweep.begin()
        self._z_motor.move_absolute(z_end, velocity=velocity, acceleration=acceleration)

        # Stop the focus detection thread
        self._stop_frame_grab_event.set()
        focus_detection_thread.join()

        # Find the best focus time, then its position
        if not self._measurements:
            print("Autofocus: no focus measurements were captured, using the middle of the sweep")
            focus_position = (z_start + z_end) / 2
            best_time, fit, method = None, None, "no measurements"
        else:
            best_time, fit, method = self._estimate_best_focus_time()
            focus_position = sweep.position_at(best_time)

        timestamps = np.array([t for t, _ in self._measurements])
        scores = np.array([s for _, s in self._measurements])
        positions = np.array([sweep.position_at(t) for t in timestamps])
        print(f"Autofocus: {len(scores)} frames scored, best focus at {focus_position:.4f} mm ({method})")

        self.last_result = {
            "focus_position": focus_position,
            "best_time": best_time,
            "method": method,
            "fit": fit,
            "timestamps": timestamps,
            "scores": scores,
            "positions": positions,
            "sweep": sweep,
            "metric": metric,
        }
        t0 = perf_counter()
        if plot and len(scores):
            path = plot_path or PLOT_DIR / f"autofocus_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            self.last_result["plot_path"] = self.plot(self.last_result, path, show_plot)
        print(f"Time to save plot: {perf_counter() - t0}s")
        # Move to the best focus position
        print(f"Autofocus: moving to best focus {focus_position:.4f} mm")
        self._z_motor.move_absolute(focus_position, velocity=self.travel_velocity,
                                    acceleration=self.travel_acceleration)
        return focus_position

    @staticmethod
    def laplacian_variance(frame: np.ndarray) -> float:
        """Variance of the Laplacian: higher = sharper."""
        return float(cv2.Laplacian(frame, cv2.CV_32F).var())

    @staticmethod
    def tenengrad(frame: np.ndarray) -> float:
        """Mean squared Sobel gradient, after a 3x3 blur against noise: higher = sharper."""
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        gx = cv2.Sobel(frame, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(frame, cv2.CV_32F, 0, 1)
        return float((gx ** 2 + gy ** 2).mean())

    @staticmethod
    def plot(result: dict, path: str | Path, show: bool = False) -> Path:
        """
        Plots the focus score of every frame against its Z position, the Gaussian fit
        and the best focus, and saves it to path.
        """

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sweep, fit = result["sweep"], result["fit"]

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(result["positions"], result["scores"], "o", ms=3, color="black",
                label=f"{result['metric']} score")
        if fit is not None:
            times = np.linspace(result["timestamps"][0], result["timestamps"][-1], 400)
            ax.plot([sweep.position_at(t) for t in times], _gaussian(times, *fit),
                    color="tab:red", lw=1.5, label="Gaussian fit")
        ax.axvline(result["focus_position"], color="tab:orange", ls="--",
                   label=f"Best focus {result['focus_position']:.4f} mm ({result['method']})")
        ax.set_xlabel("Z position (mm)")
        ax.set_ylabel("Focus score")
        ax.set_title(f"Autofocus sweep {sweep.start:.3f} -> {sweep.end:.3f} mm, "
                     f"{sweep.velocity} mm/s, {sweep.acceleration} mm/s²")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        print(f"Autofocus: plot saved as {path}")
        if show:
            plt.show()
        plt.close(fig)
        return path

    # -------------------------------------------------------------------------
    # Internal methods
    # -------------------------------------------------------------------------

    def _focus_detection_thread(self) -> None:
        """Grabs frames, timestamps and scores them until the stop event is set."""
        downscale = 0.7 if self._roi is None else 1.0   # full frames are scored smaller, ROIs at full size
        last_frame = None

        while not self._stop_frame_grab_event.is_set():
            try:
                frame = self._camera.get_frame()
                timestamp = perf_counter()

                # Skip if there's no frame, or it's the same frame as last time
                # (scoring it twice would give it a second, wrong timestamp)
                if frame is None or frame is last_frame:
                    sleep(0.001)
                    continue
                last_frame = frame

                if frame.ndim == 3:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # Apply the ROI, kept inside the frame
                if self._roi is not None:
                    x, y, w, h = self._roi
                    x, y = max(0, int(x)), max(0, int(y))
                    x2 = min(frame.shape[1], x + max(1, int(w)))
                    y2 = min(frame.shape[0], y + max(1, int(h)))
                    frame = frame[y:y2, x:x2]
                if frame.size == 0:
                    continue

                if downscale != 1.0:
                    frame = cv2.resize(frame, None, fx=downscale, fy=downscale,
                                       interpolation=cv2.INTER_AREA)

                if self._metric == "laplacian":
                    score = self.laplacian_variance(frame)
                else:
                    score = self.tenengrad(frame)
                self._measurements.append((timestamp, score))

            # Don't let one bad frame kill the thread
            except Exception as e:
                print(f"Warning: error in focus detection thread: {e}")

    def _estimate_best_focus_time(self) -> tuple[float, tuple | None, str]:
        """
        Best focus time: the center of a Gaussian fitted to (timestamp, score), the same
        fit (and starting guesses) as Components.py. If the fit fails or its peak lands
        outside the sweep, falls back to the highest score.

        Returns (best_time, fit parameters (A, mu, sigma, offset) or None, method used).
        """
        timestamps, scores = zip(*self._measurements)
        x = np.asarray(timestamps, dtype=float)
        y = np.asarray(scores, dtype=float)
        fallback = float(x[np.argmax(y)])

        if len(x) < 5:
            return fallback, None, "highest score (too few frames to fit)"

        # Initial guesses
        p0 = [y.max() - y.min(), x[np.argmax(y)], (x[-1] - x[0]) / 6, y.min()]
        try:
            popt, _ = curve_fit(_gaussian, x, y, p0=p0, maxfev=10000)
        except Exception as e:
            print(f"Autofocus: Gaussian fit failed ({e}), using the highest score")
            return fallback, None, "highest score (fit failed)"

        amplitude, mu = popt[0], popt[1]
        if amplitude <= 0 or not (x[0] <= mu <= x[-1]):
            print("Autofocus: Gaussian fit has no peak inside the sweep, using the highest score")
            return fallback, tuple(popt), "highest score (fit peak outside sweep)"
        return float(mu), tuple(popt), "Gaussian fit"


def _gaussian(x, A, mu, sigma, offset):
    return A * np.exp(-(x - mu) ** 2 / (2 * sigma ** 2)) + offset
