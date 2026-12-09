"""
Tests each device on its own: the camera, and the 3 Zaber motors.
Settings (camera id, motor serial numbers, host) come from config.json.

Run it with the cculture conda env:
    python Tests.py
"""
from AlviumCamera import CameraAlvium
from ZaberMotors import LinearZaber, ZaberController

from pathlib import Path
from time import sleep
import json


CONFIG_PATH = Path(__file__).with_name("config.json")

# Positions (mm) each motor moves to in test_zaber_movement. Edit these.
TARGET_X = 48
TARGET_Y = 17
TARGET_Z = 15

MOTOR_NAMES = ("zaber_x", "zaber_y", "zaber_z")


def _load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return json.load(file)

def _connect_zabers(config: dict) -> tuple[ZaberController, dict[str, LinearZaber]]:
    """Opens one connection to the Zaber gateway and returns the 3 motors by name."""
    controller = ZaberController(
        host=config["zaber_x"]["host"],
        tcp_port=int(config["zaber_x"]["port"]),
    )
    motors = {}
    for name in MOTOR_NAMES:
        axes = controller.get_axes(config[name]["serial_number"])
        motors[name] = LinearZaber(axes[0], name=name)
    return controller, motors

def test_camera(seconds: float = 5):
    """Connects to the camera, shows the stream for a few seconds, then stops it."""
    config = _load_config()
    camera = CameraAlvium(**config["camera"])
    camera.framerate = 5
    sleep(0.5)
    camera.show_stream()
    sleep(seconds)
    camera.stop_stream()
    print("Camera test done")

def test_zaber_positions():
    """Connects to the 3 motors and prints their positions. Nothing moves."""
    config = _load_config()
    controller, motors = _connect_zabers(config)
    try:
        for name, motor in motors.items():
            print(f"{name} (SN {config[name]['serial_number']}): {motor.get_position():.3f} mm")
    finally:
        controller.close()
    print("Zaber positions test done")

def test_zaber_movement():
    """Moves each motor, one at a time, to TARGET_X / TARGET_Y / TARGET_Z."""
    config = _load_config()
    targets = {"zaber_x": TARGET_X, "zaber_y": TARGET_Y, "zaber_z": TARGET_Z}
    controller, motors = _connect_zabers(config)
    try:
        for name, motor in motors.items():
            print(f"{name}: moving from {motor.get_position():.3f} to {targets[name]:.3f} mm...")
            motor.move_absolute(targets[name])  # waits until the motor stops
            print(f"{name}: now at {motor.get_position():.3f} mm")
    finally:
        controller.close()
    print("Zaber movement test done")

def test_autofocus(distance: float = 0.2):
    """
    Opens the camera stream and looks for the specimen where the stage is now (CellDetection,
    settings from Routine.py). If found, sets the ROI on it and autofocuses from
    current Z - distance to current Z + distance. Closes the stream at the end.
    """
    # Imported here so the other tests don't need the Routine / autofocus dependencies
    import Routine as R
    from AutofocusSystem import AutofocusSystem

    config = _load_config()
    camera = CameraAlvium(**config["camera"])
    controller, motors = _connect_zabers(config)
    z_motor = motors["zaber_z"]
    try:
        camera.show_stream()
        sleep(R.SETTLE_TIME)

        confidence, roi, _ = R._find_specimen(camera)
        if confidence < R.DETECTION_CONFIDENCE:
            print(f"Specimen not found (confidence {confidence:.2f})")
            return
        print(f"Specimen found: confidence {confidence:.2f}, ROI {roi}")

        camera.ROI = roi
        sleep(R.SETTLE_TIME)
        print(f"FPS: {camera.framerate}fps")
        current_z = z_motor.get_position()
        autofocus = AutofocusSystem(camera, z_motor, R.Z_TRAVEL_VELOCITY, R.Z_TRAVEL_ACCELERATION)
        best_z = autofocus.standard_autofocus(
            current_z - distance, current_z + distance,
            velocity=R.AUTOFOCUS_VELOCITY, acceleration=R.AUTOFOCUS_ACCELERATION,
            metric=R.AUTOFOCUS_METRIC,
        )
        print(f"Autofocus done: best focus {best_z:.4f} mm (started at {current_z:.4f} mm)")
        sleep(4)

    finally:
        camera.ROI = R.FULL_ROI
        camera.stop_stream()
        controller.close()
    print("Autofocus test done")

# Only runs when this file is executed directly. Comment out the tests you don't want.
if __name__ == "__main__":
    # input("Press enter to test camera")
    # test_camera()
    # input("Press enter to print zaber positions")
    # test_zaber_positions()
    # print("Press enter to test zaber movement")
    # test_zaber_movement()
    input("Press enter to start autofocus test")
    test_autofocus()
