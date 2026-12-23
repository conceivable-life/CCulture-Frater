import numpy as np
import cv2
import re
from threading import Event, Thread
from time import sleep, time
from queue import Queue
from typing import Callable

from pathlib import Path
from vmbpy import VmbSystem, VmbCameraError, VmbFeatureError, VmbFrameError, FrameStatus
from vmbpy import PixelFormat, Camera as VmbCamera, Frame as VmbFrame, Stream as VmbStream

# The camera refuses horizontal and vertical binning too far apart (e.g. 4 x 1), so binning is changed one
# feature at a time along these (horizontal, vertical) states: forward 1 -> 4, backward 4 -> 1.
# Patch for 1 <-> 4 only: any other binning is set directly (both features at once).
BINNING_PATH = [(1, 1), (2, 1), (2, 3), (4, 3), (4, 4)]
from vmbpy import COLOR_PIXEL_FORMATS, MONO_PIXEL_FORMATS, intersect_pixel_formats, FeatureTypes


def bit_depth(pixel_format: PixelFormat) -> int:
    """Bits per channel of a pixel format, from its name: Mono8 -> 8, Mono12 -> 12, Mono12p -> 12."""
    numbers = re.findall(r"\d+", pixel_format.name)
    return int(numbers[-1]) if numbers else 8

def to_8bit(frame: np.ndarray, bits: int) -> np.ndarray:
    """8-bit version of a frame, for display or video (a 12-bit frame is shifted 4 bits down)."""
    if frame.dtype == np.uint8:
        return frame
    return (frame >> max(bits - 8, 0)).astype(np.uint8)


class CameraAlvium():

    class _TempMonitor:
        """
        Reads DeviceTemperature from the camera on a background thread and
        classifies the result as OK / WARNING / CRITICAL / SHUTOFF.
        """
        _TEMP_WARNING  = 80.0
        _TEMP_CRITICAL = 81.0
        _TEMP_POLL_S   = 3.0
        def __init__(self, cam: VmbCamera):
            self._cam       = cam
            self._temp      = None      # last reading in °C
            self._status    = "OK"
            self.running    = False
            self._stop      = Event()
            self._thread    = Thread(target=self._run, daemon=True)

        def start(self):
            self._stop.clear()
            self._thread.start()
            self.running = True

        def stop(self):
            self._stop.set()
            self._thread.join(timeout=2)
            self.running = False

        # re-init without creating a new object (used after DeviceReset)
        def reset(self, cam: VmbCamera):
            self.stop()
            self.__init__(cam)
            self.start()

        def _run(self):
            self._enable_events()
            while not self._stop.is_set():
                try:
                    t = self._cam.DeviceTemperature.get()
                    self._temp = t

                    if   t >= self._TEMP_CRITICAL: self._status = "CRITICAL"
                    elif t >= self._TEMP_WARNING:  self._status = "WARNING"
                    else:                     self._status = "OK"

                except (AttributeError, VmbFeatureError):
                    self._temp = None  # camera does not expose temperature

                self._stop.wait(self._TEMP_POLL_S)

        def _enable_events(self):
            """Enable temperature event notifications on the camera (GigE feature)."""
            for event in ("TemperatureWarning", "TemperatureOvertemperature",
                        "TemperatureShutOff", "TemperatureOK"):
                try:
                    self._cam.EventSelector.set(event)
                    self._cam.EventNotification.set("On")
                except (AttributeError, VmbFeatureError):
                    pass

        def get_temp(self):
            return self._temp

        def get_status(self):
            return self._status 
    
    class _FrameHandler():
        """
        Unified handler for asynchronous frame capture.
        Supports both display and recording simultaneously.
        Frames are given in pixel_format (Mono8 by default, any format the camera's converts to):
        mono formats as 2-D arrays (uint8 for 8 bits, uint16 holding the raw value for 10-16 bits),
        colour formats as 3-D arrays.
        """
        def __init__(self, pixel_format: PixelFormat = PixelFormat.Mono8):
            self.pixel_format = pixel_format

            # Display queue for PyQt/UI consumption
            self.display_queue = Queue(5)
            
            # Recording queue (larger buffer for video writing)
            self.recording_queue = Queue(60)
            self.recording_enabled = False
            
            # Stats
            self.display_frames_dropped = 0
            self.recording_frames_dropped = 0
            
            # Latest frame reference for non-blocking access
            self._latest_frame = None

        @property
        def pixel_format(self) -> PixelFormat:
            """Format the frames are given in."""
            return self.__pixel_format

        @pixel_format.setter
        def pixel_format(self, value: PixelFormat):
            self.__pixel_format = value
            self.bit_depth = bit_depth(value)

        def get_display_frame(self, blocking: bool = False, timeout: float = 1.0):
            """
            Get frame for display.
            
            :param blocking: If True, blocks until frame available. If False, returns latest frame.
            :param timeout: Timeout in seconds for blocking mode.
            :return: OpenCV image (numpy array) or None
            """
            
            if not blocking:
                # frame = cv2.rotate(self._latest_frame, cv2.ROTATE_90_CLOCKWISE)
                return self._latest_frame
            try:
                frame = self.display_queue.get(timeout=timeout)
                # frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                return frame
            except Exception:
                print('No frame available for camera blocking')
                # frame = cv2.rotate(self._latest_frame, cv2.ROTATE_90_CLOCKWISE)
                return self._latest_frame
        
        def get_recording_frame(self, timeout: float = 0.5):
            """Get frame for recording."""
            try:
                return self.recording_queue.get(timeout=timeout)
            except Exception:
                return None
        
        def start_recording(self):
            """Enable recording queue."""
            self.recording_enabled = True
            self.recording_frames_dropped = 0
            # Clear any stale frames
            while not self.recording_queue.empty():
                try:
                    self.recording_queue.get_nowait()
                except Exception:
                    break
        
        def stop_recording(self):
            """Disable recording queue."""
            self.recording_enabled = False
        
        def __call__(self, cam: VmbCamera, stream: VmbStream, frame: VmbFrame):
            try:
                if frame.get_status() == FrameStatus.Complete:
                    self._handle(frame)
            except Exception as e:
                print(f"Frame handler error: {e!r}")
            finally:
                cam.queue_frame(frame)      # always give the buffer back, or the camera runs out of them

        def _handle(self, frame: VmbFrame):
            if frame.get_pixel_format() == self.__pixel_format:
                converted = frame
            else:
                converted = frame.convert_pixel_format(self.__pixel_format)

            # as_numpy_ndarray, not as_opencv_image: that one refuses Mono10 / Mono12 / Mono14
            opencv_image = converted.as_numpy_ndarray()
            if opencv_image.shape[2] == 1:
                opencv_image = opencv_image[:, :, 0]    # mono: 2-D, as OpenCV expects
            if converted is frame:
                # Not converted = a view on the camera's buffer, which is reused for later frames
                opencv_image = opencv_image.copy()

            # Always update latest frame (for non-blocking access)
            self._latest_frame = opencv_image
            
            # Feed display queue (drop old frames if full)
            try:
                self.display_queue.put_nowait(opencv_image)
            except Exception:
                # Queue full - drop oldest and add new
                try:
                    self.display_queue.get_nowait()
                    self.display_queue.put_nowait(opencv_image)
                except Exception:
                    self.display_frames_dropped += 1
            # Feed recording queue if enabled
            if self.recording_enabled:
                try:
                    self.recording_queue.put_nowait(opencv_image)
                except Exception:
                    self.recording_frames_dropped += 1
    
    def __init__(self, 
                 cam_id: str, 
                 timeout: int=1000,
                 binning: int = None,
                 roi: list[int]=None,
                 exposure_time: float=None,
                 gain: float=None):
        """
        Initialize the AlviumCamera.

        Args:
            camera_id (str): The id of the camera to use.
            timeout (int, optional): The timeout for the camera. Defaults to 1000.
            binning (int, optional): {1, 2, 4, ...} Pixel binning, applied to both axes. Defaults to None.
            roi (list[int], optional): The ROI of the camera. Defaults to None.
            exposure_time (float, optional): The exposure time of the camera. Defaults to 60.
        """
        self.__system = VmbSystem.get_instance()
        self.__camera = None
        self._timeout = timeout
        self.__in_use = False
        
        # Unified frame handler
        self._frame_handler: 'CameraAlvium._FrameHandler' = None
        self._output_format = PixelFormat.Mono8     # format frames are given in (see the pixel_format setter)
        self.__streaming = False
        self.__stop_streaming = Event()
        self.__stream_thread = None
        
        # Recording attributes
        self.__recording = False
        self.__stop_record = Event()
        self.__video_recorder = None
        self.__rec_thread = None
        self.__vid_pth = ''
        self.__vid_fps = 15
        self.__vid_color = True
        self.__vid_time = '00:00:00'
        self.__frames_dropped = 0
        self.__recording_error = None
        self.__last_frame = None
        self.frame = None

        # Multiple ROI (see set_multi_roi): regions the camera took, where each sits in the merged frame,
        # and the binning / ROI to go back to on exit_multi_roi
        self._multi_regions: list[list[int]] | None = None
        self._multi_layout: tuple[int, int, list[tuple[int, int]]] | None = None
        self._single_state: tuple[int, list[int]] | None = None

        with self.__system as sys:
            try:
                camera = sys.get_camera_by_id(cam_id)
                self.__camera = camera
                self._cam_id = cam_id
                print(f"Camera {cam_id} found")
                
            except VmbCameraError as vmb_error:
                print(f"No camera with id: {cam_id} found: {vmb_error}")
                raise
        
        self._setup_camera(binning, roi, exposure_time, gain)
        self.default_width = self.get_feature_value("WidthMax")
        self.default_height = self.get_feature_value("HeightMax")
        self.AIShow = False
        self.AIFrame = None
    
    def execute_in_system(function: Callable):
        """
        Decorator to execute a function in the system.
        :param function: The function to execute.
        :type function: Callable
        :return: The wrapped function.
        :rtype: Callable
        """
        def wrapper(self: 'CameraAlvium', *args, **kwargs):
            """
            Wrapper to execute a function in the system.
            :param self: The instance of the AlviumCamera.
            :type self: AlviumCamera
            :param args: The arguments to pass to the function.
            :type args: tuple
            :param kwargs: The keyword arguments to pass to the function.
            :type kwargs: dict
            :return: The result of the function.
            :rtype: any
            """
            if self.__in_use:
                # Already open (e.g. by the stream): used as it is
                return function(self, *args, **kwargs)
            with self.__system:
                with self.__camera:
                    self.__in_use = True
                    try:
                        result = function(self, *args, **kwargs)
                        self.__in_use = False
                        return result
                    except VmbCameraError as vmb_error:
                        print(f"Error executing function in system: {vmb_error}")
                        raise
                    finally:
                        self.__in_use = False
        return wrapper
    
    def feature_handler(function: Callable):
        """
        Decorator to change a feature while streaming is on.
        :param function: The function to execute.
        :type function: Callable
        :return: The wrapped function.
        :rtype: Callable
        """
        def wrapper(self: 'CameraAlvium', *args, **kwargs):
            if self.is_streaming:
                try:
                    self.__camera.stop_streaming()
                    # Drain the display queue to avoid stale frames
                    while not self._frame_handler.display_queue.empty():
                        try: 
                            self._frame_handler.display_queue.get_nowait()
                        except Exception: 
                            break
                    while not self._frame_handler.recording_queue.empty():
                        try: 
                            self._frame_handler.recording_queue.get_nowait()
                        except Exception: 
                            break
                    try:
                        return function(self, *args, **kwargs)
                    finally:
                        # Restart even if the change failed (e.g. a value out of range), else the camera
                        # stays stopped and every frame after this is missing
                        self.__camera.start_streaming(handler=self._frame_handler, buffer_count=10)
                except VmbCameraError as vmb_error:
                    print(f"Error trying to change feature: {vmb_error}")
                    raise
            else:
                try:
                    result = function(self, *args, **kwargs)
                    return result
                except VmbCameraError as vmb_error:
                        print(f"Error trying to change feature: {vmb_error}")
                        raise
        return wrapper
            
    @execute_in_system
    def _setup_camera(self, binning, roi, exposure_time, gain):
        """
        Apply all camera parameters in the correct order.

        Order matters for Alvium cameras:
          1. Pixel format  (affects bandwidth calculations downstream)
          2. Binning       (changes the effective sensor size)
          3. ROI / size    (offsets must be reset before changing size)
          4. Exposure      (ExposureAuto must be Off before setting manual time)
          5. GigE tuning   (packet size negotiation runs after all above)
          6. Frame rate    (max FPS depends on resolution + exposure)
        """
        # Wake from standby if a previous run left the camera suspended
        try:
            mode = self.__camera.get_feature_by_name("DevicePowerSavingMode").get()
            if mode != "Disabled":
                self.__camera.get_feature_by_name("DevicePowerSavingMode").set("Disabled")
                sleep(0.5)
                print("AlviumCamera woken from StandbyMode\n")
        except (AttributeError, VmbFeatureError):
            pass

        # 1 — PIXEL FORMAT
        #   Mono8  : 1 byte/pixel — lowest bandwidth, required for max FPS.
        #   BayerRG8 / RGB8 : color, 1–3 bytes/pixel — lower FPS.
        #   Mono12 / Mono16 : higher dynamic range, double the bandwidth.
        print("  [1/6] Pixel format → Mono8 (minimum bandwidth)...")
        try:
            self.__camera.set_pixel_format(PixelFormat.Mono8)
            print(f"OK → {self.__camera.get_pixel_format()}")
        except (AttributeError, VmbFeatureError) as e:
            print(f"Mono8 unavailable ({e}), falling back...")
            _OPENCV_FORMAT = PixelFormat.Bgr8
            cam_formats  = self.__camera.get_pixel_formats()
            color_fmts   = intersect_pixel_formats(cam_formats, COLOR_PIXEL_FORMATS)
            mono_fmts    = intersect_pixel_formats(cam_formats, MONO_PIXEL_FORMATS)
            conv_color   = [f for f in color_fmts if _OPENCV_FORMAT in f.get_convertible_formats()]
            conv_mono    = [f for f in mono_fmts  if _OPENCV_FORMAT in f.get_convertible_formats()]

            if _OPENCV_FORMAT in cam_formats: 
                self.__camera.set_pixel_format(_OPENCV_FORMAT)
            elif conv_color:                   
                self.__camera.set_pixel_format(conv_color[0])
            elif conv_mono:                     
                self.__camera.set_pixel_format(conv_mono[0])
            else:
                print("Camera has no format compatible with OpenCV.")
                raise

        # 2 — BINNING
        #   BinningHorizontal / BinningVertical: integer factor (1, 2, 4 …).
        #   binning=2 averages 2×2 pixel blocks → ½ width, ½ height, ~4× FPS.
        #   Sensitivity improves (more photons per effective pixel).
        #   Spatial resolution is reduced proportionally.
        print("  [2/6] Binning...")
        self._leave_multi_roi()             # a previous run may have left the camera in multiple ROI
        try:
            if binning is not None:
                self._change_binning(binning)
                print(f"OK → {binning}×{binning}")
        except (AttributeError, VmbFeatureError) as e:
            print(f"Error setting Binning: {e}")

        # 3 — RESOLUTION / ROI
        #   Width / Height : active area in pixels (must be a multiple of
        #                    the feature increment, typically 4 or 16).
        #   OffsetX / OffsetY : top-left corner of the ROI on the sensor.
        #   Setting offsets to 0 before changing size avoids out-of-bounds errors.
        print("  [3/6] Resolution / ROI...")
        try:
            self.__camera.OffsetX.set(0)
            self.__camera.OffsetY.set(0)
            if roi is None:
                w = self.__camera.Width.get_range()[1]   # sensor maximum width
                h = self.__camera.Height.get_range()[1]  # sensor maximum height
            else:
                w, h = roi[0], roi[1]
            self.__camera.Width.set(w)
            self.__camera.Height.set(h)
            print(f"OK → {self.__camera.Width.get()} × {self.__camera.Height.get()} px")
        except (AttributeError, VmbFeatureError) as e:
            print(f"Error setting Resolution {e}")

        # 4 — EXPOSURE
        #   ExposureAuto = 'Continuous' : camera adjusts shutter automatically.
        #   ExposureAuto = 'Off'        : manual mode, value from ExposureTime.
        #   ExposureTime (µs):
        #     • Lower → darker image, less motion blur, higher max FPS.
        #     • Upper bound ≤ 1_000_000 / target_fps  (e.g. 33 333 µs at 30 fps).
        #     • Minimum is camera-dependent (typically 10–100 µs).
        print("  [4/6] Exposure...")
        try:
            if exposure_time is None:
                self.__camera.ExposureAuto.set('Continuous')
                print("OK → Auto Continuous")
            else:
                self.__camera.ExposureAuto.set('Off')
                self.__camera.ExposureTime.set(float(exposure_time))
                print(f"OK → Manual {exposure_time} µs")
        except (AttributeError, VmbFeatureError) as e:
            print(f"Error setting Exposure: {e}")

        # 5 — GIGE TRANSPORT TUNING
        #   GevSCPD  (inter-packet delay, ticks): 0 = send packets back-to-back.
        #            Increase only if multiple cameras share the same switch port.
        #   GevSCFTD (frame transmission delay, ticks): 0 = no artificial delay.
        #   GVSPPacketSize: auto-negotiated by GVSPAdjustPacketSize.run().
        #            > 4000 bytes = Jumbo Frames active — required for full-res FPS.
        #            Enable Jumbo Frames on the NIC: set MTU to 9000 on the host.
        print("  [5/6] GigE — removing delays, negotiating packet size...")
        try:
            self.__camera.GevSCPD.set(0)
            print("GevSCPD → 0")
        except (AttributeError, VmbFeatureError) as e:
            print(f"GigE inter_Packet size error: {e}")
        try:
            self.__camera.GevSCFTD.set(0)
            print("GevSCFTD → 0")
        except (AttributeError, VmbFeatureError) as e:
            print(f"GigE Frame transmission set error: {e}")
        try:
            stream = self.__camera.get_streams()[0]
            stream.GVSPAdjustPacketSize.run()
            while not stream.GVSPAdjustPacketSize.is_done():
                pass
            size  = stream.GVSPPacketSize.get()
            jumbo = "✓ Jumbo Frames active" if size > 4000 else "⚠ Low MTU — enable Jumbo Frames on the NIC"
            print(f"GVSPPacketSize → {size} B {jumbo}")
        except (AttributeError, VmbFeatureError) as e:
            print(f"GigE Packet size not available: {e}")

        # 6 — ACQUISITION FRAME RATE
        #   AcquisitionFrameRateEnable = True : unlocks the software FPS cap.
        #   AcquisitionFrameRate : target FPS. Set to max for highest throughput.
        #   Actual FPS is limited by: resolution, exposure time, and bandwidth.
        #   Formula (approx.): max_fps ≈ 1 / (readout_time + exposure_time)
        print("  [6/6] AcquisitionFrameRate...")
        try:
            self.__camera.AcquisitionFrameRateEnable.set(True)
            min_fps, max_fps = self.__camera.AcquisitionFrameRate.get_range()
            self.__camera.AcquisitionFrameRate.set(max_fps)
            print(f"OK → {self.__camera.AcquisitionFrameRate.get():.2f} fps  "
                  f"(range: {min_fps:.1f} – {max_fps:.1f})")
        except (AttributeError, VmbFeatureError) as e:
            print(f"Error setting acquisition frame rate: {e}")

        # 7 — GAIN
        #   Set gain, if no gain is given, set 0
        print("  [7/6] Gain...")
        try:
            self.__camera.GainAuto.set('Off')
            self.__camera.Gain.set(float(gain if gain is not None else 0))
            print(f"OK → {self.__camera.Gain.get():.2f} dB")
        except (AttributeError, VmbFeatureError) as e:
            print(f"Error setting Gain: {e}")

    @property
    @execute_in_system
    def temperature(self):
        """
        Get the temperature and status of the camera.
        :return: The temperature and status (OK / WARNING / CRITICAL / SHUTOFF).
        :rtype: float, str
        """
        try:
            continuos = True
            if not hasattr(self, "temp_monitor"):
                self.temp_monitor = self._TempMonitor(self.__camera)
                self.temp_monitor.start()
                sleep(0.2)
                continuos = False
            temp = self.temp_monitor.get_temp()
            status = self.temp_monitor.get_status()
            print(f"Temperature of Alvium Camera is: {temp}, Status is: {status}")
            if not continuos:
                self.temp_monitor.stop()
            return temp, status
        except Exception as e:
            print(f"Error getting Temperature of AlviumCamera: {e}")
            raise e

    @execute_in_system
    def start_temp_monitor(self):
        """
        Starts the Thread of the continuos temperature monitor if it does not exist.
        :return: True if not error happen, False if it did.
        :rtype: bool
        """
        try:
            if not hasattr(self, "temp_monitor"):
                self.temp_monitor = self._TempMonitor(self.__camera)
                self.temp_monitor.start()
                sleep(0.2)
                print("Started Temperature Monitor")
            else:
                if not self.temp_monitor.running:
                    self.temp_monitor.reset(self.__camera)
                    print("Reseted Temperature Monitor")
                else:
                    print("Temperature Monitor already running")
            return True
        except Exception as e:
            print(f"Error starting Temperature monitor: {e}")
            return False

    @execute_in_system
    def stop_temp_monitor(self):
        """
        Stops the Thread of the continuos temperature monitor if it exist.
        :return: True if not error happen, False if it did.
        :rtype: bool
        """
        try:
            if hasattr(self, "temp_monitor"):
                if self.temp_monitor.running:
                    self.temp_monitor.stop()
                    print("Temperature Monitor stopped")
                else:
                    print("Temperature Monitor already stopped")
            else:
                print("Temperature Monitor has not been created yet")
            return True
        except Exception as e:
            print(f"Error stoping Temperature monitor: {e}")
            return False

    @property
    @execute_in_system
    def exposure_time(self):
        """
        Get the exposure time of the camera.
        :return: The exposure time.
        :rtype: float
        """
        try:
            exposure_time = self.__camera.get_feature_by_name('ExposureTime')
            return exposure_time.get()
        except AttributeError:
            try:
                exposure_time_abs = self.__camera.get_feature_by_name('ExposureTimeAbs')
                return exposure_time_abs.get()
            except AttributeError:
                raise AttributeError("ExposureTime feature not found")
    
    @exposure_time.setter
    @execute_in_system
    def exposure_time(self, value: float):
        """
        Set the exposure time of the camera.
        :param value: The exposure time to set.
        :type value: float
        """
        try:
            exposure_time = self.__camera.get_feature_by_name('ExposureTime')
            exposure_time.set(value)
        except AttributeError:
            try:
                exposure_time_abs = self.__camera.get_feature_by_name('ExposureTimeAbs')
                exposure_time_abs.set(value)
            except AttributeError:
                raise AttributeError("ExposureTime feature not found")

    @property
    @execute_in_system
    def gain(self):
        """
        Get the gain of the camera in dB.
        :return: The gain.
        :rtype: float
        """
        return self.__camera.get_feature_by_name('Gain').get()

    @gain.setter
    @execute_in_system
    def gain(self, value: float):
        """
        Set the gain of the camera in dB. Turns automatic gain off first,
        otherwise the camera doesn't accept a manual value.
        :param value: The gain to set.
        :type value: float
        """
        self.__camera.get_feature_by_name('GainAuto').set('Off')
        self.__camera.get_feature_by_name('Gain').set(float(value))

    @execute_in_system
    def set_max_framerate(self):
        try:
            self.__camera.AcquisitionFrameRateEnable.set(True)
            min_fps, max_fps = self.__camera.AcquisitionFrameRate.get_range()
            self.__camera.AcquisitionFrameRate.set(max_fps)
            print(f"Framerate set to {self.__camera.AcquisitionFrameRate.get():.2f} fps")
        except (AttributeError, VmbFeatureError) as e:
            print(f"Error setting acquisition frame rate: {e}")

    @property
    @execute_in_system
    def framerate(self):
        try:
            return self.__camera.AcquisitionFrameRate.get()
        except (AttributeError, VmbFeatureError) as e:
            print(f"Error getting acquisition frame rate: {e}")

    @framerate.setter
    @execute_in_system
    def framerate(self, fps: float):
        try:
            self.__camera.AcquisitionFrameRateEnable.set(True)
            min_fps, max_fps = self.__camera.AcquisitionFrameRate.get_range()
            target = max_fps if fps is None else min(max(fps, min_fps), max_fps)
            self.__camera.AcquisitionFrameRate.set(target)
            print(f"Framerate set to {self.__camera.AcquisitionFrameRate.get():.2f} fps")
        except (AttributeError, VmbFeatureError) as e:
            print(f"Error setting acquisition frame rate: {e}")
    
    @execute_in_system
    def auto_exposure_modes(self):
        """
        Get the available auto exposure modes.
        :return: The available auto exposure modes.
        :rtype: list[str]
        """
        try:
            auto_exposure_modes = self.__camera.get_feature_by_name('ExposureAuto')
            modes = auto_exposure_modes.get_available_entries()
            entries = []
            for mode in modes:
                entries.append(mode.as_tuple()[0])
            return entries
        except VmbFeatureError:
            raise AttributeError("ExposureAuto feature not found")
    
    @execute_in_system
    def auto_gain_modes(self):
        """
        Get the available auto gain modes.
        :return: The available auto gain modes.
        :rtype: list[str]
        """
        try:
            auto_gain_modes = self.__camera.get_feature_by_name('GainAuto')
            modes = auto_gain_modes.get_available_entries()
            entries = []
            for mode in modes:
                entries.append(mode.as_tuple()[0])
            return entries
        except VmbFeatureError:
            raise AttributeError("GainAuto feature not found")
    
    @property
    @execute_in_system
    def auto_exposure(self):
        """
        Get the auto exposure mode of the camera.
        :return: The auto exposure mode.
        :rtype: str
        """
        try:
            auto_exposure = self.__camera.get_feature_by_name('ExposureAuto')
            return auto_exposure.get()
        except VmbFeatureError:
            raise AttributeError("ExposureAuto feature not found")
    
    @auto_exposure.setter
    @execute_in_system
    def auto_exposure(self, mode: str='Continuous'):
        """
        Set the auto exposure mode of the camera.
        :param mode: The auto exposure mode to set.
        :type mode: str
        """
        valid_modes = self.auto_exposure_modes()
        if mode.capitalize() not in valid_modes:
            raise ValueError(f"Invalid auto exposure mode: {mode}. Valid modes: {valid_modes}")
        try:
            auto_exposure = self.__camera.get_feature_by_name('ExposureAuto')
            auto_exposure.set(mode)
        except VmbFeatureError:
            raise AttributeError("ExposureAuto feature not found")
    
    @property
    @execute_in_system
    def auto_gain(self):
        """
        Get the auto gain mode of the camera.
        :return: The auto gain mode.
        :rtype: str
        """
        try:
            auto_gain = self.__camera.get_feature_by_name('GainAuto')
            return auto_gain.get()
        except VmbFeatureError:
            raise AttributeError("GainAuto feature not found")
    
    @auto_gain.setter
    @execute_in_system
    def auto_gain(self, mode: str='Continuous'):
        """
        Set the auto gain mode of the camera.
        :param mode: The auto gain mode to set.
        :type mode: str
        """
        valid_modes = self.auto_gain_modes()
        if mode.capitalize() not in valid_modes:
            raise ValueError(f"Invalid auto gain mode: {mode}. Valid modes: {valid_modes}")
        try:
            auto_gain = self.__camera.get_feature_by_name('GainAuto')
            auto_gain.set(mode)
        except VmbFeatureError:
            raise AttributeError("GainAuto feature not found")
    
    @property
    @execute_in_system
    def ROI(self):
        """
        Get the ROI of the camera.
        :return: The ROI.
        :rtype: list[int]
        """
        try:
            width = self.__camera.get_feature_by_name('Width')
            height = self.__camera.get_feature_by_name('Height')
            offset_x = self.__camera.get_feature_by_name('OffsetX')
            offset_y = self.__camera.get_feature_by_name('OffsetY')
            return [width.get(), height.get(), offset_x.get(), offset_y.get()]
        except VmbFeatureError:
            raise AttributeError("ROI feature not found")
    
    @ROI.setter
    @execute_in_system
    @feature_handler
    def ROI(self, value: list[int]):
        """
        Set the ROI of the camera.
        :param value: The ROI to set.
        :type value: list[int]
        """
        def align(val: int, feat: FeatureTypes) -> int:
            """Round val down to the nearest multiple of the feature increment."""
            try:
                inc = feat.get_increment()
            except Exception:
                inc = 16
            return (val // max(inc, 1)) * max(inc, 1)
    
        try:
            self._leave_multi_roi()         # multiple ROI locks the size and offsets
            self._single_state = None
            width = self.__camera.get_feature_by_name('Width')
            height = self.__camera.get_feature_by_name('Height')
            offset_x = self.__camera.get_feature_by_name('OffsetX')
            offset_y = self.__camera.get_feature_by_name('OffsetY')

            # Reset the offsets BEFORE reading the size limits: the camera's max width/height
            # is the sensor size minus the current offset, so reading them first would cap a
            # "full" ROI at e.g. 3552 x 2848 after a small ROI at offset (960, 1664)
            offset_x.set(0)
            offset_y.set(0)
            max_w, max_h = width.get_range()[1], height.get_range()[1]
            w = align(min(value[0], max_w), width)
            h = align(min(value[1], max_h), height)

            width.set(w)
            height.set(h)

            # Offset ranges depend on the width/height just set, so query them
            # live instead of trusting the theoretical (max_w - w) / (max_h - h).
            max_x, max_y = offset_x.get_range()[1], offset_y.get_range()[1]
            x = value[2] if value[2] is not None else (max_w - w) // 2
            y = value[3] if value[3] is not None else (max_h - h) // 2
            x = align(min(x, max_x), offset_x)
            y = align(min(y, max_y), offset_y)

            offset_x.set(x)
            offset_y.set(y)

            try:
                fps_f   = self.__camera.get_feature_by_name("AcquisitionFrameRate")
                fps_max = fps_f.get_range()[1]
                fps_f.set(fps_max)
            except (AttributeError, VmbFeatureError):
                fps_max = 0.0
                
        except VmbFeatureError as e:
            print(e)
            raise AttributeError("ROI feature not found")

    @property
    @execute_in_system
    def binning(self) -> int:
        """Pixel binning, same on both axes: 1 = full resolution, 4 = every 4 x 4 pixels read as one."""
        return int(self.__camera.get_feature_by_name("BinningHorizontal").get())

    @staticmethod
    def _align(value: int, feat) -> int:
        """Rounds value down to a multiple of the feature's increment."""
        try:
            inc = max(int(feat.get_increment()), 1)
        except Exception:
            inc = 8
        return (int(value) // inc) * inc

    def _change_binning(self, binning: int) -> None:
        """
        Sets both binnings to binning (camera already open). Order:
          1. offsets to 0 (the maximum width / height is the sensor minus the offset)
          2. width / height shrunk to what fits at the new binning (else the binning change is refused)
          3. binning: between 1 and 4, one feature at a time along BINNING_PATH (the camera refuses
             horizontal and vertical too far apart); anything else, both set directly
        """
        feature = self.__camera.get_feature_by_name
        width, height = feature("Width"), feature("Height")
        binning_h, binning_v = feature("BinningHorizontal"), feature("BinningVertical")
        current = (int(binning_h.get()), int(binning_v.get()))

        # 1. Offsets to 0
        feature("OffsetX").set(0)
        feature("OffsetY").set(0)

        # 2. Size that fits at the new binning (sensor = max size now x current binning of that axis)
        sensor_w = width.get_range()[1] * current[0]
        sensor_h = height.get_range()[1] * current[1]
        width.set(self._align(min(width.get(), sensor_w // binning), width))
        height.set(self._align(min(height.get(), sensor_h // binning), height))

        # 3. Binning
        target = (binning, binning)
        if current == target:
            return
        if current not in BINNING_PATH or target not in BINNING_PATH:
            print(f"Binning {current} -> {target} isn't on BINNING_PATH, set directly")
            binning_h.set(binning)
            binning_v.set(binning)
            return
        i, j = BINNING_PATH.index(current), BINNING_PATH.index(target)
        states = BINNING_PATH[i + 1:j + 1] if j > i else BINNING_PATH[j:i][::-1]
        for h, v in states:                 # each state differs from the one before in one feature only
            if h != int(binning_h.get()):
                binning_h.set(h)
            if v != int(binning_v.get()):
                binning_v.set(v)

    @execute_in_system
    @feature_handler
    def set_binning_and_roi(self, binning: int, roi: list[int]) -> list[int]:
        """
        Sets the binning and the ROI together (one stream restart). roi = [width, height, offset_x, offset_y]
        in pixels AT THE NEW BINNING: with binning 4 the full sensor is [1128, 1128, 0, 0]; with binning 1 a
        450 px ROI is given in full-resolution pixels. Returns the ROI the camera took (sizes rounded down to
        its increments). The camera's size limits depend on the offsets and the binning, so the order is:
          1. offsets to 0
          2. width / height shrunk to what fits at the new binning (else the binning change is refused)
          3. binning, step by step between 1 and 4 (see _change_binning)
          4. width / height (limits read now, at the new binning)
          5. offsets (limits read now, for the new size)
        """
        feature = self.__camera.get_feature_by_name
        width, height = feature("Width"), feature("Height")
        offset_x, offset_y = feature("OffsetX"), feature("OffsetY")
        align = self._align

        # 0. Out of multiple ROI (it locks the size / offsets and refuses binning)
        self._leave_multi_roi()

        # 1-3. Offsets to 0, size shrunk to fit, binning (step by step, see _change_binning)
        self._change_binning(binning)

        # 4. Size, within the new binning's limits
        width.set(align(min(roi[0], width.get_range()[1]), width))
        height.set(align(min(roi[1], height.get_range()[1]), height))

        # 5. Offsets, within the new size's limits
        offset_x.set(align(min(roi[2], offset_x.get_range()[1]), offset_x))
        offset_y.set(align(min(roi[3], offset_y.get_range()[1]), offset_y))

        # Frame rate to the new maximum; no frame of the old size is given out after this
        try:
            fps = feature("AcquisitionFrameRate")
            fps.set(fps.get_range()[1])
        except (AttributeError, VmbFeatureError):
            pass
        if self._frame_handler is not None:
            self._frame_handler._latest_frame = None
        return [width.get(), height.get(), offset_x.get(), offset_y.get()]

    # ------------------------------------------------------------------ multiple ROI
    # Only on Alvium GigE / USB models with a Sony IMX global shutter sensor (MultipleRegionControl in the
    # Alvium Features Reference). The camera sends ONE merged frame holding all regions; split_frame cuts it
    # back into one image per region. Multi-ROI refuses binning and ReverseX / ReverseY, so set_multi_roi
    # goes to binning 1 and exit_multi_roi puts back the binning and ROI from before.

    @property
    def is_multi_roi(self) -> bool:
        """True while the camera is in multiple ROI mode (set_multi_roi until exit_multi_roi)."""
        return self._multi_regions is not None

    @property
    def multi_regions(self) -> list[list[int]] | None:
        """Regions the camera took, [[width, height, offset_x, offset_y], ...] in sensor pixels, or None."""
        return None if self._multi_regions is None else [list(r) for r in self._multi_regions]

    @property
    def can_split_frame(self) -> bool:
        """True if split_frame works for the current regions (the merged frame has the expected size)."""
        return self._multi_layout is not None

    @staticmethod
    def _set_switch(feat, on: bool) -> None:
        """Sets an on/off feature, whether the camera has it as a Boolean or as an On / Off enumeration."""
        if hasattr(feat, "get_available_entries"):
            feat.set("On" if on else "Off")
        else:
            feat.set(on)

    @staticmethod
    def _get_switch(feat) -> bool:
        """Reads an on/off feature, Boolean or On / Off enumeration."""
        value = feat.get()
        return str(value) == "On" if hasattr(feat, "get_available_entries") else bool(value)

    @staticmethod
    def _compress_axis(spans: list[tuple[int, int]]) -> tuple[int, list[int]]:
        """
        spans = [(start, length), ...] of the regions on one sensor axis. Returns the merged frame's length on
        that axis and where each span starts in it: sensor lines no region uses are dropped, the rest keep
        their order (regions side by side on the sensor are side by side in the merged frame).
        """
        merged: list[list[int]] = []
        for start, length in sorted(spans):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], start + length)
            else:
                merged.append([start, start + length])
        starts = []
        for start, _ in spans:
            out = 0
            for a, b in merged:
                if a <= start < b:
                    starts.append(out + start - a)
                    break
                out += b - a
        return sum(b - a for a, b in merged), starts

    def _leave_multi_roi(self) -> None:
        """
        Camera already open: switches multiple ROI off if it's on, so Width / Height / OffsetX / OffsetY can
        be set again (the camera then applies Region0's size and position to the single ROI). Does nothing
        on cameras without multiple ROI.
        """
        try:
            enable = self.__camera.get_feature_by_name("MultipleRegionEnable")
            if self._get_switch(enable):
                self._set_switch(enable, False)
        except VmbFeatureError:
            pass
        self._multi_regions = None
        self._multi_layout = None

    @execute_in_system
    @feature_handler
    def set_multi_roi(self, regions: list[list[int]]) -> list[list[int]]:
        """
        Multiple ROI: the camera crops 2 to 4 separate regions of the sensor and sends them in one merged
        frame (split it with split_frame). regions = [[width, height, offset_x, offset_y], ...] in sensor
        (full-resolution) pixels; they must not overlap. Sizes and offsets are rounded down to the camera's
        increments; a region smaller than the camera's minimum (608 px wide on the G5-2040) gets the minimum.

        The first call goes from single ROI to multiple ROI: it remembers the binning and ROI (for
        exit_multi_roi), turns off ReverseX / ReverseY and goes to binning 1. Later calls only move the
        regions. The camera also turns off defect pixel correction, and auto exposure / gain only look at
        Region0. Returns the regions the camera took.
        """
        if not 2 <= len(regions) <= 4:
            raise ValueError(f"Multiple ROI takes 2 to 4 regions, got {len(regions)}")
        for i, a in enumerate(regions):
            for j, b in enumerate(regions[i + 1:], i + 1):
                if a[2] < b[2] + b[0] and b[2] < a[2] + a[0] and a[3] < b[3] + b[1] and b[3] < a[3] + a[1]:
                    raise ValueError(f"Region{i} {a} and Region{j} {b} overlap")

        feature = self.__camera.get_feature_by_name
        try:
            enable = feature("MultipleRegionEnable")
            selector = feature("SubRegionSelector")
        except VmbFeatureError:
            raise AttributeError(f"Camera {self._cam_id} has no multiple ROI "
                                 "(only Alvium GigE / USB with a Sony IMX global shutter sensor)")
        available = [str(e) for e in selector.get_available_entries()]
        if len(regions) > len(available):
            raise ValueError(f"Camera {self._cam_id} has {len(available)} regions, got {len(regions)}")

        if self._get_switch(enable):
            # Already in multiple ROI: back to single ROI while the regions move (subregions are set in
            # single ROI mode and take effect when MultipleRegionEnable goes True). Binning stays 1.
            self._set_switch(enable, False)
        else:
            # From single ROI: remember where to go back to, then what multiple ROI refuses
            self._single_state = (int(feature("BinningHorizontal").get()),
                                  [feature(n).get() for n in ("Width", "Height", "OffsetX", "OffsetY")])
            for name in ("ReverseX", "ReverseY"):
                try:
                    if feature(name).get():
                        feature(name).set(False)
                except VmbFeatureError:
                    pass
            self._change_binning(1)
        self._multi_regions = None
        self._multi_layout = None
        feature("MultipleRegionArrangement").set("Free")

        # Extra regions off first: each region's size / offset limits depend on the regions that are on,
        # so Region0 gets the whole sensor to move in and none overlaps an old position half way through
        sub_mode = feature("SubRegionMode")
        for name in available[1:]:
            selector.set(name)
            self._set_switch(sub_mode, False)

        sub_w, sub_h = feature("SubRegionWidth"), feature("SubRegionHeight")
        sub_x, sub_y = feature("SubRegionOffsetX"), feature("SubRegionOffsetY")
        align = self._align
        for name, (w, h, x, y) in zip(available, regions):
            selector.set(name)
            sub_x.set(0)                    # offsets to 0 first: the size limits are the sensor minus them
            sub_y.set(0)
            # At least the camera's minimum (608 px wide on the G5-2040), else it refuses the size
            (min_w, max_w), (min_h, max_h) = sub_w.get_range(), sub_h.get_range()
            sub_w.set(max(min_w, align(min(w, max_w), sub_w)))
            sub_h.set(max(min_h, align(min(h, max_h), sub_h)))
            sub_x.set(align(min(x, sub_x.get_range()[1]), sub_x))
            sub_y.set(align(min(y, sub_y.get_range()[1]), sub_y))
            if name != available[0]:        # Region0 is always on
                self._set_switch(sub_mode, True)

        self._set_switch(enable, True)

        # Regions as the camera took them, and where each lands in the merged frame
        taken = []
        for name in available[:len(regions)]:
            selector.set(name)
            taken.append([sub_w.get(), sub_h.get(), sub_x.get(), sub_y.get()])
        out_w, xs = self._compress_axis([(r[2], r[0]) for r in taken])
        out_h, ys = self._compress_axis([(r[3], r[1]) for r in taken])
        frame_w, frame_h = feature("Width").get(), feature("Height").get()
        self._multi_regions = taken
        if (frame_w, frame_h) == (out_w, out_h):
            self._multi_layout = (out_w, out_h, list(zip(xs, ys)))
        else:
            # The camera packs the regions differently from what split_frame assumes: refuse to split
            # rather than cut the wrong pixels
            self._multi_layout = None
            print(f"Warning: multi-ROI frame is {frame_w} x {frame_h}, split_frame expected {out_w} x {out_h} "
                  f"for regions {taken}; split_frame is disabled for this layout")

        try:
            fps = feature("AcquisitionFrameRate")
            fps.set(fps.get_range()[1])
        except (AttributeError, VmbFeatureError):
            pass
        if self._frame_handler is not None:
            self._frame_handler._latest_frame = None
        return [list(r) for r in taken]

    def split_frame(self, frame: np.ndarray = None) -> list[np.ndarray]:
        """
        Cuts a merged multi-ROI frame into one image per region, in the order given to set_multi_roi.
        frame = None takes one with get_frame(). Each image is a copy of shape (height, width[, channels]).
        """
        if self._multi_regions is None:
            raise RuntimeError("Not in multiple ROI mode: call set_multi_roi first")
        if self._multi_layout is None:
            raise RuntimeError(f"The camera's merged frame doesn't match the expected layout for regions "
                               f"{self._multi_regions}; check a frame by hand")
        if frame is None:
            frame = self.get_frame()
        out_w, out_h, starts = self._multi_layout
        if frame.shape[:2] != (out_h, out_w):
            raise ValueError(f"Frame is {frame.shape[1]} x {frame.shape[0]}, the multi-ROI frame is "
                             f"{out_w} x {out_h} (a frame from before the ROI changed?)")
        return [frame[y:y + r[1], x:x + r[0]].copy() for (x, y), r in zip(starts, self._multi_regions)]

    def exit_multi_roi(self, binning: int = None, roi: list[int] = None) -> list[int]:
        """
        Leaves multiple ROI and goes back to a single ROI: by default the binning and ROI from before
        set_multi_roi; or binning / roi given here (roi = [width, height, offset_x, offset_y] at that binning,
        as for set_binning_and_roi). Returns the ROI the camera took.
        """
        if self._single_state is None and not self.is_multi_roi and binning is None and roi is None:
            return self.ROI                 # not in multiple ROI (and no half-done set_multi_roi): nothing to undo
        saved_binning, saved_roi = self._single_state or (None, None)
        if binning is None:
            binning = saved_binning if saved_binning is not None else 1
        if roi is None:
            # Nothing saved for this binning: full sensor (set_binning_and_roi caps the size to the sensor)
            roi = saved_roi if saved_roi is not None and binning == saved_binning else [10**6, 10**6, 0, 0]
        result = self.set_binning_and_roi(binning, roi)     # leaves multi-ROI first (_leave_multi_roi)
        self._single_state = None
        return result

    @property
    def pixel_format(self) -> PixelFormat:
        """Format the frames are given in (get_frame, display, recording)."""
        return self._output_format

    @pixel_format.setter
    @execute_in_system
    @feature_handler
    def pixel_format(self, value: PixelFormat):
        """
        Sets the format of the frames, e.g. PixelFormat.Mono12. The camera is set to send that format
        (or, if it doesn't have it, one that converts to it, e.g. Mono12p) and the frames are given in it.
        The camera can't change it while acquiring, so the stream is stopped and restarted, and the
        frame rate is set to the new maximum (12 bits = twice the data of 8).
        """
        formats = self.__camera.get_pixel_formats()
        if value in formats:
            sent = value
        else:
            convertible = [f for f in formats if value in f.get_convertible_formats()]
            if not convertible:
                raise ValueError(f"Camera {self._cam_id} can't give {value}; it has {[str(f) for f in formats]}")
            sent = convertible[0]
        self.__camera.set_pixel_format(sent)
        self._output_format = value
        if self._frame_handler is not None:
            self._frame_handler.pixel_format = value
            self._frame_handler._latest_frame = None    # so no frame of the old format is given out
        try:
            fps = self.__camera.get_feature_by_name("AcquisitionFrameRate")
            fps.set(fps.get_range()[1])
        except (AttributeError, VmbFeatureError):
            pass
        print(f"Pixel format: camera sends {sent}, frames given in {value}")

    @property
    def bit_depth(self) -> int:
        """Bits per pixel of the frames given (8 for Mono8, 12 for Mono12)."""
        return bit_depth(self._output_format)

    @execute_in_system
    def get_feature_value(self, name: str):
        """
        Get a feature value by name. Works while streaming.
        :param name: The name of the feature to get.
        :type name: str
        :return: The feature value.
        """
        try:
            return self.__camera.get_feature_by_name(name).get()
        except VmbFeatureError:
            raise AttributeError(f"Feature {name} not found")
        except Exception as e:
            print(f"Error getting feature {name}: {e}")
            raise
    
    @execute_in_system
    @feature_handler
    def set_feature_value(self, name: str, value):
        """
        Set a feature value by name. Works while streaming.
        :param name: The name of the feature to set.
        :type name: str
        :param value: The value to set.
        """
        try:
            feature = self.__camera.get_feature_by_name(name)
            feature.set(value)
        except VmbFeatureError:
            raise AttributeError(f"Feature {name} not found")
        except Exception as e:
            print(f"Error setting feature {name}: {e}")
            raise
    
    @execute_in_system
    def get_direct_frame(self, pixel_format: PixelFormat = None):
        """
        Get a frame from the camera.
        Note: The camera doesnt allow to get frames while streaming.
        :param pixel_format: The pixel format of the frame. None = the one set with pixel_format (Mono8 by default).
        :type pixel_format: PixelFormat
        :return: The frame (2-D for mono formats).
        :rtype: np.ndarray
        """
        if pixel_format is None:
            pixel_format = self._output_format
        try:
            frame = self.__camera.get_frame(timeout_ms=self._timeout)
            if frame.get_pixel_format() != pixel_format:
                frame = frame.convert_pixel_format(pixel_format)
            print(f"Frame received with pixel format: {frame.get_pixel_format()}")
            image = frame.as_numpy_ndarray()
            return image[:, :, 0].copy() if image.shape[2] == 1 else image.copy()
        except VmbFrameError:
            raise AttributeError("Frame not found")
        except Exception as e:
            print(f"Error getting frame: {e}")
            raise
    
    def get_frame(self):
        try:
            if self.is_streaming:
                frame = self.get_display_frame(False, 0.1)
                self.__last_frame = frame
            else:
                frame = self.get_direct_frame()
            self.frame = frame
            return self.frame
        except Exception as e:
            print(f"Error getting frame: {e}")
            if self.__last_frame is None:
                try:
                    width, height = self.ROI[0], self.ROI[1]
                except Exception:
                    width, height = self.default_width, self.default_height
                return np.zeros((height, width, 3), dtype=np.uint8)
            else:
                return self.__last_frame

    @property
    def is_streaming(self) -> bool:
        """Check if the camera is currently streaming."""
        return self.__streaming
    
    def start_streaming(self, pixel_format: PixelFormat = None) -> None:
        """
        Start camera streaming in background thread.
        Use get_display_frame() or current_frame to retrieve frames.
        Designed for PyQt integration - call from QTimer to update display.
        Recording can be started/stopped independently while streaming.
        pixel_format: format the frames are given in; None = the one set with pixel_format (Mono8 by default).
        To make the camera itself send another format (e.g. 12 bits), use the pixel_format setter.
        """
        if self.__streaming:
            print(f'Camera {self._cam_id} is already streaming.')
            return

        self.__stop_streaming.clear()
        if pixel_format is not None:
            self._output_format = pixel_format
        self._frame_handler = self._FrameHandler(self._output_format)
        
        self.__stream_thread = Thread(target=self._stream_loop, daemon=True)
        self.__stream_thread.start()
        # Wait for streaming to actually start
        for _ in range(self._timeout):  # Wait up to 2 seconds
            if self.__streaming:
                break
            sleep(0.1)
        
        if not self.__streaming:
            raise RuntimeError(f'Streaming may not have started for camera {self._cam_id}')
        print(f'Streaming started for camera {self._cam_id}')
    
    @execute_in_system
    def _stream_loop(self) -> None:
        """
        Internal streaming loop that keeps the camera context open.
        Runs in a background thread.
        """
        try:
            
            self.__camera.start_streaming(handler=self._frame_handler, buffer_count=10)
            self.__streaming = True
            print(f'Streaming started for camera {self._cam_id}')
            
            # Keep context open until stop is requested
            while not self.__stop_streaming.is_set():
                sleep(0.05)
            
        except VmbCameraError as e:
            print(f"Streaming error: {e}")
        finally:
            # Never raise from here: an exception would skip resetting the streaming flag
            # and leave the display loop running forever. Retry once, then just warn.
            for attempt in range(2):
                try:
                    self.__camera.stop_streaming()
                    break
                except Exception as e:
                    print(f'Warning: stop_streaming failed for camera {self._cam_id} '
                          f'(attempt {attempt + 1}/2): {e!r}')
                    sleep(0.2)
            self.__streaming = False
            print(f'Streaming stopped for camera {self._cam_id}')
    
    @property
    @execute_in_system
    def access_mode(self):
        return self.__camera.get_all_features()

    def stop_stream(self) -> None:
        """Stop camera streaming. Recording must be stopped first."""
        if not self.__streaming:
            print(f'Camera {self._cam_id} is not streaming.')
            return
        
        # Stop recording first if active
        if self.__recording:
            self.stop_recording()
        
        self.__stop_streaming.set()
        if self.__stream_thread and self.__stream_thread.is_alive():
            self.__stream_thread.join(timeout=3.0)
        
        self._frame_handler = None
    
    def get_display_frame(self, blocking: bool = False, timeout: float = 0.1):
        """
        Get the latest frame for display.
        
        :param blocking: If True, waits for next frame. If False, returns latest available.
        :param timeout: Timeout in seconds when blocking.
        :return: OpenCV image (numpy array) or None if no frame available.
        
        Usage with PyQt QTimer:
            def update_display(self):
                frame = self.camera.get_display_frame()
                if frame is not None:
                    # Convert to QImage and display
                    ...
        """
        if not self._frame_handler:
            print(f'No frame handler for camera {self._cam_id}')
            return None
        return self._frame_handler.get_display_frame(blocking=blocking, timeout=timeout)
    
    @property
    def actual_frame(self) -> np.ndarray | None:
        """
        Get the current/latest frame from the camera.
        Useful for sending frames to an API or processing.
        
        :return: OpenCV image (numpy array) or None if not streaming.
        
        Usage:
            camera.start_streaming()
            frame = camera.current_frame
            if frame is not None:
                # Send to API, process, etc.
                response = api.analyze(frame)
        """
        if not self._frame_handler:
            return None
        return self._frame_handler._latest_frame
    
    def _display_loop(self, window_name: str, width: int, height: int):
        """
        Display loop for the camera.
        :param window_name: The name of the window.
        :type window_name: str
        :param width: The width of the window.
        :type width: int
        :param height: The height of the window.
        :type height: int
        """
        start_time = time()
        prev_frtime = time()
        window_created = False
        fps_txt_pos = (
            int(0.77 * width),
            int(0.99 * height),
        )
        while self.__streaming:
            # Use blocking mode to wait for frames
            frame = self.get_display_frame(blocking=False, timeout=1.0)
            if frame is None:
                sleep(0.1)  # Prevent CPU spin
                continue

            # 12-bit frames shown as 8 bits (imshow would divide them by 256: almost black)
            frame = to_8bit(frame, self.bit_depth)

            # Resize if needed
            h, w = frame.shape[:2]
            if w != width or h != height:
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            
            # # Show FPS
            # new_frtime = time()
            # if new_frtime - prev_frtime > 0:
            #     fps = 'FPS: {:.1f}'.format(1 / (new_frtime - prev_frtime))
            #     cv2.putText(frame, fps, fps_txt_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 255, 0), 1)
            # prev_frtime = new_frtime
            # # Time elapsed since streaming started
            # actual_time = new_frtime - start_time
            # # Format elapsed time
            # minutes, seconds = divmod(actual_time, 60)
            # hours, minutes = divmod(minutes, 60)
            # elapsed_time = '{}:{:02d}:{:02d}'.format(
            #     int(hours),
            #     int(minutes),int(seconds)
            # )
            # cv2.putText(frame, elapsed_time, (0, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 255, 155), 1)
            cv2.imshow(window_name, frame)
            window_created = True
            
            if cv2.waitKey(1) == 27:  # ESC
                break
        
        # Only destroy window if it was actually created
        if window_created:
            cv2.destroyWindow(window_name)
            
    
    # Legacy method for OpenCV display (backward compatibility)
    def show_stream(self, window_name: str = 'Preview', width: int = 700, height: int = 700):
        """
        Show stream using OpenCV window (legacy/testing).
        For PyQt, use start_streaming() + get_display_frame() instead.
        """
        if not self.__streaming:
            self.start_streaming()
            # Wait for first frames to be captured
            sleep(0.5)
        print(f'Showing stream for camera {self._cam_id}')
        Thread(target=self._display_loop, args=[window_name, width, height], daemon=True).start()
    
    @property
    def is_recording(self) -> bool:
        """Check if recording is currently active."""
        return self.__recording
    
    @property
    def recording_status(self) -> dict:
        """
        Get the current recording status.
        
        Returns:
            dict: Dictionary containing recording status information
        """
        return {
            "is_recording": self.__recording,
            "frames_dropped": self.__frames_dropped,
            "error": self.__recording_error,
            "output_path": self.__vid_pth,
            "fps": self.__vid_fps,
            "recording_time": self.__vid_time
        }
    
    def start_recording(self, output_path: str, fps: int = 15, color: bool = True) -> None:
        """
        Start recording video in the background.
        Requires streaming to be active (call start_streaming() first).
        Recording runs alongside display - both work simultaneously.
        
        :param output_path: Path where the video will be saved
        :type output_path: str
        :param fps: Frames per second. Defaults to 15.
        :type fps: int
        :param color: Whether to record in color. Defaults to True.
        :type color: bool
        """
        if output_path is None:
            print('No output path provided. Recording will not be saved.')
            return
        
        if not self.__streaming:
            print('Streaming not active. Starting streaming automatically.')
            self.start_streaming()
        
        try:
            if self.__recording:
                print(
                    f'A recording of camera {self._cam_id} is already active. '
                    f'Stop the recording before starting a new one.'
                )
                return
            
            # Validate and process output path
            pth = Path(output_path)
            vid_format = str.lower(pth.suffix)
            if not pth.parent.exists():
                pth.parent.mkdir(parents=True)
            if vid_format == '.avi':
                fourcc = cv2.VideoWriter.fourcc(*'DIVX')
            elif vid_format == '.mp4':
                fourcc = cv2.VideoWriter.fourcc(*'MP4V')
            else:
                print('File format not supported, recording as AVI')
                pth = pth.parent / Path(f'{pth.stem}.avi')
                fourcc = cv2.VideoWriter.fourcc(*'DIVX')
            
            self.__vid_pth = str(pth)
            self.__vid_fps = fps
            self.__vid_color = color
            self.__frames_dropped = 0
            self.__recording_error = None
            self.__stop_record.clear()
            self.__vid_time = '00:00:00'
            self.__last_frame = None
            
            # Get camera resolution from ROI
            roi = self.ROI
            width, height = roi[0], roi[1]
            
            # Initialize video writer
            self.__video_recorder = cv2.VideoWriter(
                self.__vid_pth,
                fourcc,
                fps,
                (width, height),
                color
            )
            
            print(
                f'Video recorder for {self._cam_id} created: {self.__vid_pth} '
                f'({width}x{height} @ {fps}fps)'
            )
            
            # Enable recording on frame handler
            if self._frame_handler == None:
                raise RuntimeError(f'Frame handler for camera {self._cam_id} is not available')
            
            self._frame_handler.start_recording()
            # Start recording thread
            self.__recording = True
            self.__rec_thread = Thread(target=self._process_recording, daemon=True)
            self.__rec_thread.start()
            print(f'Started recording from camera {self._cam_id}')
        
        except Exception as e:
            print(f"Failed to start recording: {str(e)}")
            self.__recording_error = str(e)
            self._cleanup_recording()
            raise
    
    def stop_recording(self) -> None:
        """
        Safely stop the recording. Streaming continues for display.
        """
        if not self.__recording:
            print(f'There is no active recording for camera {self._cam_id}')
            return
        
        try:
            # Disable recording on frame handler first
            if self._frame_handler:
                self._frame_handler.stop_recording()
            
            self.__stop_record.set()
            if self.__rec_thread and self.__rec_thread.is_alive():
                print(f'Stopping recording for camera {self._cam_id}')
                self.__rec_thread.join(timeout=5.0)
            self._cleanup_recording()
            print(f"Recording stopped for camera {self._cam_id}")
        
        except Exception as e:
            print(f"Error while stopping recording: {str(e)}")
            self.__recording_error = str(e)
            self._cleanup_recording()
    
    def _cleanup_recording(self) -> None:
        """
        Clean up recording resources and reset state.
        Does not affect streaming - only recording resources.
        """
        try:
            if self.__video_recorder:
                print(f'Releasing video recorder for camera {self._cam_id}')
                self.__video_recorder.release()
            self.__video_recorder = None
            self.__recording = False
            self.__rec_thread = None
            self.__stop_record.clear()
            
            # Get dropped frames from handler
            if self._frame_handler:
                self.__frames_dropped += self._frame_handler.recording_frames_dropped
            
            if self.__frames_dropped > 0:
                print(f"Total frames dropped during recording: {self.__frames_dropped}")
        
        except Exception as e:
            print(f"Error during recording cleanup: {str(e)}")
    
    def _process_recording(self) -> None:
        """
        Process frames from the recording queue and write them to the video file.
        Handles frame timing to match the target FPS.
        """
        try:
            num_frames = 0
            prev_frame_time = time()
            wait_time = 0
            window_frames = self.__vid_fps
            
            while not self.__stop_record.is_set():
                new_frame_time = time()
                
                if num_frames > 0:
                    delta_time = new_frame_time - prev_frame_time
                    wait_time += 1 / self.__vid_fps - delta_time
                    if wait_time > 0:
                        sleep(wait_time)
                    if num_frames % window_frames == 0:
                        wait_time = 0
                
                # Get frame from recording queue
                frame = None
                if self._frame_handler:
                    frame = self._frame_handler.get_recording_frame(timeout=0.5)
                
                if frame is not None:
                    # Video is 8-bit; a colour video needs 3 channels
                    frame = to_8bit(frame, self.bit_depth)
                    if frame.ndim == 2 and self.__vid_color:
                        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                    try:
                        self.__video_recorder.write(frame)
                        num_frames += 1
                        self.__last_frame = frame
                    except Exception as e:
                        self.__frames_dropped += 1
                        print(f"Error writing frame: {str(e)}")
                        if self.__last_frame is not None:
                            try:
                                self.__video_recorder.write(self.__last_frame)
                                num_frames += 1
                            except Exception:
                                pass
                else:
                    # No frame available, use last frame if available
                    if self.__last_frame is not None:
                        self.__video_recorder.write(self.__last_frame)
                        num_frames += 1
                
                prev_frame_time = new_frame_time
            
            # Calculate recording duration
            total_seconds = num_frames / self.__vid_fps if self.__vid_fps > 0 else 0
            minutes, seconds = divmod(total_seconds, 60)
            hours, minutes = divmod(minutes, 60)
            self.__vid_time = '{}:{:02d}:{:02d}'.format(
                int(hours), int(minutes), int(seconds)
            )
            print(f'Recording finished: {num_frames} frames, duration: {self.__vid_time}')
        
        except Exception as e:
            self.__recording_error = str(e)
            print(f"Error in recording process: {str(e)}")
        finally:
            try:
                if self.__video_recorder:
                    self.__video_recorder.release()
                self.__video_recorder = None
                self.__recording = False
                self.__stop_record.clear()
            except Exception as e:
                print(f"Error during recording cleanup: {str(e)}")

