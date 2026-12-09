from enum import Enum

from zaber_motion import DeviceDbSourceType as zm_device_db_source_type
from zaber_motion import Library as zm_library
from zaber_motion import Units as zm_units
from zaber_motion.ascii import Connection as zm_connection
from zaber_motion.ascii.axis import Axis as zm_axis
from zaber_motion.ascii.axis import AxisType as zm_axis_type
from zaber_motion.exceptions import (
    InvalidParkStateException as zm_InvalidParkStateException,
)

class MovementType(Enum):
    ABSOLUTE = 1
    RELATIVE = 2

class Zaber():
    """
    Zaber class to control the components. (UNITS in mm and mm/s,
    degrees and degrees/s)
    
    :param controller: The controller to which the Zaber is connected
    :type controller: class: `ZaberController`
    """
    def __init__(
            self,
            axis: zm_axis,
            length_units: zm_units,
        ):
        self._axis = axis
        self._length_units = length_units
        self._logger = None

    def get_axis_position(
            self
        ) -> float:
        """
        Requests the current position of the axis

        """
        if self._axis.axis_type == zm_axis_type.ROTARY:
            return self._axis.get_position(zm_units.ANGLE_DEGREES)
        else:
            return self._axis.get_position(self._length_units)

    @property
    def d(self) -> float:
        """
        Returns the current position of the axis

        """
        return self.get_axis_position()
    
    def home_axis(self):
        """
        Homes the current axis

        """
        print(f'Homming {self._axis.device.name} axis {self._axis.axis_number}...')
        self._axis.home()
        print(f'{self._axis.device.name} axis {self._axis.axis_number} homed.')
    
    def park_axis(self):
        """
        Parks the current axis

        """
        try:
            print(f'Parking {self._axis.device.name} axis {self._axis.axis_number}...')
            self._axis.park()
            print(f'{self._axis.device.name} axis {self._axis.axis_number} parked.')
        except zm_InvalidParkStateException as e:
            print(f'Error parking {self._axis.device.name} axis {self._axis.axis_number}: {e}')

    def unpark_axis(self):
        """
        Unparks the current axis

        """
        print(f'Unparking {self._axis.device.name} axis {self._axis.axis_number}...')
        self._axis.unpark()
        print(f'{self._axis.device.name} axis {self._axis.axis_number} unparked.')

class ZaberController():
    """
    Creates an instance of the controller and automatically detects devices

    :param port: The port to stablish the serial connection
    :type port: str | int
    :param baudrate: Sets the baudrate speed for the connection, defaults to 115200
    :type baudrate: int, optional
    :param timeout: Timeout for connection, defaults to 10
    :type timeout: float, optional
    :param device_db_path: Path to a local devices-public.sqlite file so no
    internet connection is needed. If None, the database is downloaded once
    and cached locally, defaults to None
    :type device_db_path: str, optional
    """

    def __init__(self, host: str | None=None, tcp_port: int=55550, port: str | None=None,
                 baudrate: int=115200, device_db_path: str | None=None):
        # Use host (+ tcp_port) for Ethernet, e.g. host="zaber-145389.local".
        # Use port for USB/serial, e.g. port="COM3".
        if (host is None) == (port is None):
            raise ValueError("Provide either 'host' (TCP) or 'port' (serial), not both")
        self._logger = None
        if device_db_path is not None:
            print(f'Using local device database {device_db_path}.')
            zm_library.set_device_db_source(zm_device_db_source_type.FILE, device_db_path)
        else:
            zm_library.enable_device_db_store()
        print('Connecting Zaber...')
        if host is not None:
            connection = zm_connection.open_tcp(host, tcp_port)
            print(f'Connected over TCP to {host}:{tcp_port}.')
        else:
            connection = zm_connection.open_serial_port(port, baud_rate=baudrate)
            print(f'Connected over serial to {port}.')
        device_list = connection.detect_devices()
        self.connected_devices = {} 
        self.connection = connection

        for device in device_list:
            axis_count = device.axis_count
            types = [
                device.get_axis(i).axis_type for i in range(1, axis_count + 1)
            ]
            axes =  [
                device.get_axis(i) for i in range(1, axis_count + 1)
            ]
            
            self.connected_devices[device.serial_number] = {
                'axis_count' : axis_count,
                'types' : types,
                'axes' : axes
            }

        print(f'{len(self.connected_devices)} devices detected')

    def __del__(self):
        try:
            self.connection.close()
        except:
            pass
        
    def get_axes(self, serial_number: int):
        """
        Gets the axes according to its serial number

        :param serial_number: Serial number of the Zaber to be used 
        :type serial_number: int
        """
        if serial_number not in self.connected_devices:
            raise RuntimeError(
                f'No Zaber device with serial number {serial_number} found. '
                f'Available serial numbers: {list(self.connected_devices.keys())}'
            )
        return self.connected_devices[serial_number]['axes']

    def close(self):
        """
        Closes the connection to all the devices

        """
        self.connection.close()

class LinearZaber(Zaber):
    """
    Controls only linear axis type Zaber

    :param axis: Instance of the axis provided by the controller 
    :type axis: zm_axis
    :param length_units: Units of length used for movements
    :type length_units: class:`zaber_motion.Units`
    :param velocity_units: Units of velocity used for movements
    :type velocity_units: class:`zaber_motion.Units`
    """

    def __init__(
            self,
            axis: zm_axis,
            length_units: zm_units=zm_units.LENGTH_MILLIMETRES,
            velocity_units: zm_units=zm_units.VELOCITY_MILLIMETRES_PER_SECOND,
            max_d: float=300,
            min_d: float=0,
            name: str=""
            ):
        
        self._axis = axis
        self._length_units = length_units
        self._velocity_units = velocity_units
        self.name = name
        self.min_d = min_d
        self.max_d = max_d
        super().__init__(self._axis, self._length_units)

    @property
    def d(self):
        return self.get_axis_position()

    @property
    def is_moving(self) -> bool:
        """
        Returns True while the axis is moving

        """
        return self._axis.is_busy()

    def wait_until_idle(self):
        """
        Blocks until the axis stops moving

        """
        self._axis.wait_until_idle()

    def stop(self):
        """
        Stops the axis immediately

        """
        self._axis.stop(wait_until_idle=False)

    # ------------------------------------------------------------------
    # Same methods as AURA's ZaberMotor, so scripts copied from
    # AURA_HW_CONTROLLER (e.g. Routine.py) work unchanged. Unlike move(),
    # these raise errors instead of printing them.
    # ------------------------------------------------------------------

    def move_absolute(self, position: float, wait: bool=True,
                      velocity: float=0, acceleration: float=0) -> None:
        """
        Moves to an absolute position (mm). velocity (mm/s) and acceleration (mm/s^2)
        apply to this move only; 0 means use the axis' maxspeed / accel settings.
        """
        self._axis.move_absolute(
            position, self._length_units, wait_until_idle=wait,
            velocity=velocity, velocity_unit=self._velocity_units,
            acceleration=acceleration,
            acceleration_unit=zm_units.ACCELERATION_MILLIMETRES_PER_SECOND_SQUARED,
        )

    def move_relative(self, distance: float, wait: bool=True) -> None:
        """Moves by a distance from the current position (mm)"""
        self._axis.move_relative(distance, self._length_units, wait_until_idle=wait)

    def home(self, wait: bool=True) -> None:
        """Homes the axis"""
        self._axis.home(wait_until_idle=wait)

    def get_position(self) -> float:
        """Current position (mm)"""
        return float(self._axis.get_position(self._length_units))

    def get_travel_range(self) -> tuple[float, float]:
        """Lowest and highest positions the axis can reach (mm)"""
        lowest = self._axis.settings.get("limit.min", self._length_units)
        highest = self._axis.settings.get("limit.max", self._length_units)
        return (lowest, highest)

    def get_max_speed(self) -> float:
        """Max speed used for moves (mm/s)"""
        return float(self._axis.settings.get("maxspeed", self._velocity_units))

    def set_max_speed(self, speed: float) -> None:
        """Sets the max speed used for moves (mm/s)"""
        self._axis.settings.set("maxspeed", speed, self._velocity_units)

    def get_acceleration(self) -> float:
        """Acceleration (mm/s^2)"""
        return float(self._axis.settings.get("accel", zm_units.ACCELERATION_MILLIMETRES_PER_SECOND_SQUARED))

    def set_acceleration(self, accel: float) -> None:
        """Sets the acceleration (mm/s^2)"""
        self._axis.settings.set("accel", accel, zm_units.ACCELERATION_MILLIMETRES_PER_SECOND_SQUARED)

    def move(
            self,
            position: float,
            velocity: float=0,
            movement_type: MovementType=MovementType.ABSOLUTE,
            velocity_units: zm_units=None,
            length_units: zm_units=None,
            wait: bool=True
            ):
        """
        Moves the linear axis to a position that can be absolute or relative
        
        :param position: Target position or amount to move the axis.
        :type position: float
        :param velocity: Movement velocity. Default value of 0 indicates that
        the maxspeed setting is used instead.
        :type velocity: float
        :param movement_type: Determines if the movement will be absolute or 
        relative.Default: ABSOLUTE
        :type movement_type: class.`tako.utils.MovementType`
        :param velocity_units: Units of velocity used for movements
        :type velocity_units: class:`zaber_motion.Units`
        :param length_units: Units of length used for movements
        :type length_units: class:`zaber_motion.Units`
        :param wait: If True (default), returns only when the motor has
        stopped. If False, returns right after sending the command; use
        wait_until_idle() later to wait for it to finish.
        :type wait: bool
        """

        if length_units is not None:
            ln_un = length_units
        else:
            ln_un = self._length_units
            
        if velocity_units is not None:
            vl_un = velocity_units
        else:
            vl_un = self._velocity_units

        if self._axis.axis_type != zm_axis_type.LINEAR:
            print('move_linear_axis fucntion only receives linear axes, to move ' 
                  'rotational axes use the function '
                  '"move_rotational_axis"'
            )
            return
        try:
            if movement_type == MovementType.ABSOLUTE:
                self._axis.move_absolute(
                    position=position,
                    unit=ln_un,
                    wait_until_idle=wait,
                    velocity=velocity,
                    velocity_unit=vl_un
                )
            elif movement_type == MovementType.RELATIVE:
                if position == 0.0:
                    print(
                        f'Relative movement sent to axis: {self._axis.axis_number} '
                        f'of device: {self._axis.device.name} is 0.0. '\
                        'No movement will be send to device'
                    )
                    return
                self._axis.move_relative(
                    position=position,
                    unit=ln_un,
                    wait_until_idle=wait,
                    velocity=velocity,
                    velocity_unit=vl_un
            )
            else:
                raise TypeError('Wrong movement type sent.')
            if wait:
                print(f'{self._axis.device.name}, axis {self._axis.axis_number} '
                            f'moved to {self.get_axis_position()}')
            else:
                print(f'{self._axis.device.name}, axis {self._axis.axis_number} '
                            f'moving to {position} (not waiting)')
        except Exception as e:
            print(f'Error moving {self._axis.device.name}, axis {self._axis.axis_number}: {e}')

