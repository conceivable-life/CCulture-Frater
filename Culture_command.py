from ZaberMotors import LinearZaber, ZaberController
from Utils import Dish
from AlviumCamera import CameraAlvium
from threading import Thread

from pathlib import Path
import json


CONFIG_PATH = Path(__file__).with_name("config.json")

class C_Culture:

    def __init__(self):

        with open(CONFIG_PATH, "r", encoding="utf-8") as file:
            config = json.load(file)

        # Two cameras. frontal_camera is the one the routine uses. backward_camera is only connected
        # if its cam_id is filled in config.json (None otherwise).
        self.frontal_camera = CameraAlvium(**config["frontal_camera"])
        self.backward_camera = None
        if config.get("backward_camera", {}).get("cam_id"):
            self.backward_camera = CameraAlvium(**config["backward_camera"])
        else:
            print("backward_camera: no cam_id in config.json, not connected")

        # The 3 Zabers are daisy-chained behind one gateway, so open ONE
        # connection and take each motor's axis from it by serial number.
        self.zaber_controller = ZaberController(
            host=config["zaber_x"]["host"],
            tcp_port=int(config["zaber_x"]["port"]),
        )
        self.x_motor = self._connect_zaber(config["zaber_x"], "x")
        self.y_motor = self._connect_zaber(config["zaber_y"], "y")
        self.z_motor = self._connect_zaber(config["zaber_z"], "z")
        # Each dish: XY of its well 1 and the Z where it is in focus (reference positions, from config.json)
        self.dish_front = Dish([config["front_dish_well_1_origin_x"], config["front_dish_well_1_origin_y"]], config["spacing"],
                               config["front_dish_focus_position_z"])
        self.dish_back  = Dish([config["back_dish_well_1_origin_x"], config["back_dish_well_1_origin_y"]], config["spacing"],
                               config["back_dish_focus_position_z"])

    def _connect_zaber(self, zaber_config: dict, name: str) -> LinearZaber:
        axes = self.zaber_controller.get_axes(zaber_config["serial_number"])
        return LinearZaber(axes[0], name=name)

    def move_xy_to(self, xy_position: list):
        x_thread = Thread(target=self.x_motor.move, args=(xy_position[0],))
        y_thread = Thread(target=self.y_motor.move, args=(xy_position[1],))
        x_thread.start()
        y_thread.start()
        x_thread.join()
        y_thread.join()