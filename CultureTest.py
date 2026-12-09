from Culture_command import C_Culture
from time import sleep

c = C_Culture()

c.camera.show_stream()

for well in range(c.dish.number_of_wells):
    c.z_motor.move_absolute(12.06)
    print(f"Going to well position {well}")
    c.move_xy_to(c.dish.well[well])
    sleep(1)

c.camera.stop_stream()