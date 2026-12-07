import customtkinter
from Culture_command import C_Culture
from Routine import test_sweep_one_cycle
from cv2 import imwrite
from datetime import datetime


class C_Culture_UI:

    def __init__(self, root: customtkinter.CTk, use_robot: bool):

        # Dimensions of the UI
        self.WIDTH = 750
        self.HEIGHT = 650
        self.WIDTH_PADDING = 10

        # Set the root window
        self.root = root
        self.root.title("C:Culture UI")
        self.root.geometry(f"{self.WIDTH}x{self.HEIGHT}+0+0")

        # Set the appearance of the app
        customtkinter.set_appearance_mode("dark")
        customtkinter.set_default_color_theme("dark-blue")

        # Set robot attribute
        if use_robot:
            self.culture = C_Culture()
        else:
            self.culture = None

        # Main font for UI
        self.font_name = "Arial"

        # Green and Red colors to denote activation and deactivation or similar
        self.red = "#680808"
        self.green = "#096619"

        # Function to close the app
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        # Create a single tab view
        self.tab_view = customtkinter.CTkTabview(master=self.root, width=self.WIDTH - self.WIDTH_PADDING, height=self.HEIGHT)
        self.tab_view.pack(pady=20)

        # Add the tabs to the tab view
        self.tab_view.add("Routine")
        self.tab_view.add("Camera")
        self.tab_view.add("Stage")

        # Create the tabs
        self._create_routine_tab()
        self._create_camera_tab()
        self._create_stage_tab()

    def on_closing(self):
        self.root.destroy()

# Creation of tabs
    def _create_routine_tab(self):

        # UI elements
        self.routine_title_font = (self.font_name, 24)
        self.routine_font = (self.font_name, 12)
        self.routine_button_font = (self.font_name, 16)
        self.routine_entry_width = 200
        self.routine_button_height = 50

        # Routine grid layout organization variables
        self.padxvalroutine = 15
        self.padyvalroutine = 6

        # Routine tab
        self.routine_tab = self.tab_view.tab("Routine")

        # Title label for Routine section
        self.routine_title_label = customtkinter.CTkLabel(master=self.routine_tab, text="Routine", font=self.routine_title_font)

        # Instructions text for Routine section (one line per step, "\n" starts a new line)
        self.routine_instructions_label_txt = (
            "Instrucciones:\n"
            "1. En Camera, presionar Start stream.\n"
            "2. En Stage, presionar Go to Well 1.\n"
            "3. Centrar el pozo lo mejor posible en la imagen.\n"
            "4. Configurar los siguientes parámetros (todos son opcionales):\n"
            ">> Focus position: plano focal donde se buscarán las células.\n"
            ">> Offset for sweep: rango de búsqueda alrededor del Focus position. Ej. 0.3 = ±0.3 (recorrido total de 0.6).\n"
            ">> Templates path: carpeta con los templates (ROIs de células). Para cambiarla, hacer clic derecho en la carpeta, seleccionar Copy as path y pegar la ruta. Se buscan 12 imágenes por pozo (~0.2 s). Se recomienda incluir imágenes enfocadas y desenfocadas.\n"
            ">> Vel/Acc XY: velocidad y aceleración entre pozos. Valores mayores reducen el tiempo de movimiento, pero pueden desplazar las células.\n"
            ">> Vel/Acc Z: velocidad y aceleración durante el focus sweep. La cámara captura a 82 FPS; ajustar para maximizar la velocidad sin perder demasiadas imágenes.\n"
        )

        # Instructions label for Routine section
        self.routine_instructions_label = customtkinter.CTkLabel(master=self.routine_tab, text=self.routine_instructions_label_txt, font=self.routine_font, justify="left", anchor="w", wraplength=self.WIDTH - self.WIDTH_PADDING - 4 * self.padxvalroutine)

        # Entries for Routine section
        self.routine_focus_position_entry = customtkinter.CTkEntry(master=self.routine_tab, placeholder_text="Focus position", font=self.routine_font, width=self.routine_entry_width)
        self.routine_sweep_offset_entry = customtkinter.CTkEntry(master=self.routine_tab, placeholder_text="Offset for sweep", font=self.routine_font, width=self.routine_entry_width)
        self.routine_template_path_entry = customtkinter.CTkEntry(master=self.routine_tab, placeholder_text="Template path", font=self.routine_font, width=self.routine_entry_width)
        self.routine_velocity_xy_entry = customtkinter.CTkEntry(master=self.routine_tab, placeholder_text="Velocity XY", font=self.routine_font, width=self.routine_entry_width)
        self.routine_acceleration_xy_entry = customtkinter.CTkEntry(master=self.routine_tab, placeholder_text="Acceleration XY", font=self.routine_font, width=self.routine_entry_width)
        self.routine_velocity_z_entry = customtkinter.CTkEntry(master=self.routine_tab, placeholder_text="Velocity Z", font=self.routine_font, width=self.routine_entry_width)
        self.routine_acceleration_z_entry = customtkinter.CTkEntry(master=self.routine_tab, placeholder_text="Acceleration Z", font=self.routine_font, width=self.routine_entry_width)

        # Buttons for Routine section
        self.routine_start_btn = customtkinter.CTkButton(master=self.routine_tab, text="Start Routine", font=self.routine_button_font, height=self.routine_button_height, fg_color=self.green, command=self.routine_start)

        # Grid layout organization for Routine section
        self.routine_tab.grid_columnconfigure((0, 1, 2), weight=1)
        self.routine_title_label.grid(row=0, column=0, columnspan=3, padx=self.padxvalroutine, pady=self.padyvalroutine * 4)
        self.routine_focus_position_entry.grid(row=1, column=0, padx=self.padxvalroutine, pady=self.padyvalroutine)
        self.routine_sweep_offset_entry.grid(row=1, column=1, padx=self.padxvalroutine, pady=self.padyvalroutine)
        self.routine_template_path_entry.grid(row=1, column=2, padx=self.padxvalroutine, pady=self.padyvalroutine)
        self.routine_velocity_xy_entry.grid(row=2, column=0, padx=self.padxvalroutine, pady=self.padyvalroutine)
        self.routine_acceleration_xy_entry.grid(row=2, column=1, padx=self.padxvalroutine, pady=self.padyvalroutine)
        self.routine_velocity_z_entry.grid(row=2, column=2, padx=self.padxvalroutine, pady=self.padyvalroutine)
        self.routine_acceleration_z_entry.grid(row=3, column=1, padx=self.padxvalroutine, pady=self.padyvalroutine)
        self.routine_start_btn.grid(row=4, column=0, columnspan=3, padx=self.padxvalroutine, pady=self.padyvalroutine * 4, sticky="ew")
        self.routine_instructions_label.grid(row=5, column=0, columnspan=3, padx=self.padxvalroutine, pady=self.padyvalroutine, sticky="ew")

    def _create_camera_tab(self):

        # UI elements
        self.cam_title_font = (self.font_name, 24)
        self.cam_font = (self.font_name, 12)
        self.cam_button_font = (self.font_name, 16)
        self.cam_entry_width = 200
        self.cam_button_height = 40

        # Camera grid layout organization variables
        self.padxvalcam = 15
        self.padyvalcam = 6

        # Camera variables initialization
        self.cam_focus_step_size = 1.0

        # Camera tab
        self.cam_tab = self.tab_view.tab("Camera")

        # Title label for Camera section
        self.cam_title_label = customtkinter.CTkLabel(master=self.cam_tab, text="Camera", font=self.cam_title_font)

        # Entries for Camera section
        self.cam_exp_time_entry = customtkinter.CTkEntry(master=self.cam_tab, placeholder_text="Enter exp time", font=self.cam_font, width=self.cam_entry_width)
        self.cam_gain_entry = customtkinter.CTkEntry(master=self.cam_tab, placeholder_text="Enter gain", font=self.cam_font, width=self.cam_entry_width)
        self.cam_roi_entry = customtkinter.CTkEntry(master=self.cam_tab, placeholder_text="Enter ROI", font=self.cam_font, width=self.cam_entry_width)
        self.cam_focus_step_entry = customtkinter.CTkEntry(master=self.cam_tab, placeholder_text="Set focus step", font=self.cam_font)

        # Buttons for Camera section
        self.cam_start_stop_stream_btn = customtkinter.CTkButton(master=self.cam_tab, text="Start stream", font=self.cam_button_font, height=self.cam_button_height, fg_color=self.green, command=self.camera_start_stop_stream)
        self.cam_set_exp_time_btn = customtkinter.CTkButton(master=self.cam_tab, text="Set exp time", font=self.cam_font, command=self.camera_set_exp_time)
        self.cam_set_gain_btn = customtkinter.CTkButton(master=self.cam_tab, text="Set gain", font=self.cam_font, command=self.camera_set_gain)
        self.cam_set_roi_btn = customtkinter.CTkButton(master=self.cam_tab, text="Set ROI", font=self.cam_font, command=self.camera_set_roi)
        self.cam_focus_up_btn = customtkinter.CTkButton(master=self.cam_tab, text="Focus ↑", font=self.cam_font, command=self.camera_focus_up)
        self.cam_focus_down_btn = customtkinter.CTkButton(master=self.cam_tab, text="⬇ Focus", font=self.cam_font, command=self.camera_focus_down)
        self.cam_update_settings_btn = customtkinter.CTkButton(master=self.cam_tab, text="Update settings", font=self.cam_font, command=self.camera_update_settings)
        self.cam_save_frame_btn = customtkinter.CTkButton(master=self.cam_tab, text="Save frame", font=self.cam_font, command=self.camera_save_frame)
        self.cam_set_focus_step_btn = customtkinter.CTkButton(master=self.cam_tab, text="Set step size", font=self.cam_font, command=self.camera_set_focus_step_size)

        # Labels for current status
        self.cam_exp_time_label = customtkinter.CTkLabel(master=self.cam_tab, text="Exp time: -", font=self.cam_font)
        self.cam_gain_label = customtkinter.CTkLabel(master=self.cam_tab, text="Gain: -", font=self.cam_font)
        self.cam_roi_label = customtkinter.CTkLabel(master=self.cam_tab, text="ROI: -", font=self.cam_font)
        self.cam_focus_pos_label = customtkinter.CTkLabel(master=self.cam_tab, text="Focus pos: -", font=self.cam_font)
        self.cam_fps_label = customtkinter.CTkLabel(master=self.cam_tab, text="FPS: -", font=self.cam_font)
        self.cam_focus_step_label = customtkinter.CTkLabel(master=self.cam_tab, text=f"Focus step size: {self.cam_focus_step_size}", font=self.cam_font)

        # Grid layout organization for Camera section
        self.cam_tab.grid_columnconfigure((0, 1, 2), weight=1)
        self.cam_title_label.grid(row=0, column=0, columnspan=3, padx=self.padxvalcam, pady=self.padyvalcam * 4)
        self.cam_start_stop_stream_btn.grid(row=1, column=0, columnspan=3, padx=self.padxvalcam, pady=self.padyvalcam * 2, sticky="ew")
        self.cam_exp_time_entry.grid(row=2, column=0, padx=self.padxvalcam, pady=self.padyvalcam)
        self.cam_set_exp_time_btn.grid(row=2, column=1, padx=self.padxvalcam, pady=self.padyvalcam)
        self.cam_exp_time_label.grid(row=2, column=2, padx=self.padxvalcam, pady=self.padyvalcam)
        self.cam_gain_entry.grid(row=3, column=0, padx=self.padxvalcam, pady=self.padyvalcam)
        self.cam_set_gain_btn.grid(row=3, column=1, padx=self.padxvalcam, pady=self.padyvalcam)
        self.cam_gain_label.grid(row=3, column=2, padx=self.padxvalcam, pady=self.padyvalcam)
        self.cam_roi_entry.grid(row=4, column=0, padx=self.padxvalcam, pady=self.padyvalcam)
        self.cam_set_roi_btn.grid(row=4, column=1, padx=self.padxvalcam, pady=self.padyvalcam)
        self.cam_roi_label.grid(row=4, column=2, padx=self.padxvalcam, pady=self.padyvalcam)
        self.cam_focus_up_btn.grid(row=5, column=0, padx=self.padxvalcam, pady=self.padyvalcam)
        self.cam_focus_down_btn.grid(row=5, column=1, padx=self.padxvalcam, pady=self.padyvalcam)
        self.cam_focus_pos_label.grid(row=5, column=2, padx=self.padxvalcam, pady=self.padyvalcam)
        self.cam_focus_step_entry.grid(row=6, column=0, columnspan=2, padx=self.padxvalcam, pady=self.padyvalcam, sticky="ew")
        self.cam_fps_label.grid(row=6, column=2, padx=self.padxvalcam, pady=self.padyvalcam)
        self.cam_set_focus_step_btn.grid(row=7, column=0, columnspan=2, padx=self.padxvalcam, pady=self.padyvalcam, sticky="ew")
        self.cam_focus_step_label.grid(row=7, column=2, padx=self.padxvalcam, pady=self.padyvalcam)
        self.cam_save_frame_btn.grid(row=8, column=0, columnspan=2, padx=self.padxvalcam, pady=self.padyvalcam, sticky="ew")
        self.cam_update_settings_btn.grid(row=8, column=2, padx=self.padxvalcam, pady=self.padyvalcam)

    def _create_stage_tab(self):

        # UI elements
        self.stage_title_font = (self.font_name, 24)
        self.stage_font = (self.font_name, 12)
        self.stage_arrow_font = (self.font_name, 20)
        self.stage_entry_width = 140
        self.stage_arrow_size = 60

        # Stage grid layout organization variables
        self.padxvalstage = 12
        self.padyvalstage = 6

        # Initialize stage variables
        self.stage_step_size = 0.25

        # Stage tab
        self.stage_tab = self.tab_view.tab("Stage")

        # Title label for Stage section
        self.stage_title_label = customtkinter.CTkLabel(master=self.stage_tab, text="Stage", font=self.stage_title_font)

        # Entries for Stage section
        self.stage_step_size_entry = customtkinter.CTkEntry(master=self.stage_tab, placeholder_text="Enter step size", font=self.stage_font, width=self.stage_entry_width)
        self.stage_x_position_entry = customtkinter.CTkEntry(master=self.stage_tab, placeholder_text="X position", font=self.stage_font, width=self.stage_entry_width)
        self.stage_y_position_entry = customtkinter.CTkEntry(master=self.stage_tab, placeholder_text="Y position", font=self.stage_font, width=self.stage_entry_width)

        # Arrow buttons for Stage section
        self.stage_left_btn = customtkinter.CTkButton(master=self.stage_tab, text="←", font=self.stage_arrow_font, width=self.stage_arrow_size, height=self.stage_arrow_size, command=self.stage_move_left)
        self.stage_up_btn = customtkinter.CTkButton(master=self.stage_tab, text="↑", font=self.stage_arrow_font, width=self.stage_arrow_size, height=self.stage_arrow_size, command=self.stage_move_up)
        self.stage_right_btn = customtkinter.CTkButton(master=self.stage_tab, text="→", font=self.stage_arrow_font, width=self.stage_arrow_size, height=self.stage_arrow_size, command=self.stage_move_right)
        self.stage_down_btn = customtkinter.CTkButton(master=self.stage_tab, text="⬇", font=self.stage_arrow_font, width=self.stage_arrow_size, height=self.stage_arrow_size, command=self.stage_move_down)

        # Buttons for Stage section
        self.stage_set_step_size_btn = customtkinter.CTkButton(master=self.stage_tab, text="Set step size", font=self.stage_font, width=self.stage_entry_width, command=self.stage_set_step_size)
        self.stage_go_to_x_btn = customtkinter.CTkButton(master=self.stage_tab, text="Go to X", font=self.stage_font, width=self.stage_entry_width, command=self.stage_go_to_x)
        self.stage_go_to_y_btn = customtkinter.CTkButton(master=self.stage_tab, text="Go to Y", font=self.stage_font, width=self.stage_entry_width, command=self.stage_go_to_y)
        self.stage_update_settings_btn = customtkinter.CTkButton(master=self.stage_tab, text="Update settings", font=self.stage_font, width=self.stage_entry_width, command=self.stage_update_settings)
        self.stage_go_to_well_1_btn = customtkinter.CTkButton(master=self.stage_tab, text="Go to Well 1", font=self.stage_font, width=self.stage_entry_width, command=self.stage_go_to_well_1)

        # Labels for current status
        self.stage_step_size_label = customtkinter.CTkLabel(master=self.stage_tab, text=f"Step size: {self.stage_step_size}", font=self.stage_font)
        self.stage_x_pose_label = customtkinter.CTkLabel(master=self.stage_tab, text="X pose: -", font=self.stage_font)
        self.stage_y_pose_label = customtkinter.CTkLabel(master=self.stage_tab, text="Y pose: -", font=self.stage_font)

        # Grid layout organization for Stage section
        self.stage_tab.grid_columnconfigure((0, 1, 2, 3, 4, 5), weight=1)
        self.stage_title_label.grid(row=0, column=0, columnspan=6, padx=self.padxvalstage, pady=self.padyvalstage * 4)
        self.stage_up_btn.grid(row=1, column=1, padx=self.padxvalstage, pady=self.padyvalstage)
        self.stage_left_btn.grid(row=2, column=0, padx=self.padxvalstage, pady=self.padyvalstage)
        self.stage_right_btn.grid(row=2, column=2, padx=self.padxvalstage, pady=self.padyvalstage)
        self.stage_down_btn.grid(row=3, column=1, padx=self.padxvalstage, pady=self.padyvalstage)
        self.stage_step_size_entry.grid(row=1, column=3, padx=self.padxvalstage, pady=self.padyvalstage)
        self.stage_set_step_size_btn.grid(row=2, column=3, padx=self.padxvalstage, pady=self.padyvalstage)
        self.stage_step_size_label.grid(row=3, column=3, padx=self.padxvalstage, pady=self.padyvalstage)
        self.stage_x_position_entry.grid(row=1, column=4, padx=self.padxvalstage, pady=self.padyvalstage)
        self.stage_go_to_x_btn.grid(row=2, column=4, padx=self.padxvalstage, pady=self.padyvalstage)
        self.stage_x_pose_label.grid(row=3, column=4, padx=self.padxvalstage, pady=self.padyvalstage)
        self.stage_update_settings_btn.grid(row=4, column=4, padx=self.padxvalstage, pady=self.padyvalstage)
        self.stage_go_to_well_1_btn.grid(row=5, column=4, padx=self.padxvalstage, pady=self.padyvalstage)
        self.stage_y_position_entry.grid(row=1, column=5, padx=self.padxvalstage, pady=self.padyvalstage)
        self.stage_go_to_y_btn.grid(row=2, column=5, padx=self.padxvalstage, pady=self.padyvalstage)
        self.stage_y_pose_label.grid(row=3, column=5, padx=self.padxvalstage, pady=self.padyvalstage)

# Routine functions
    @staticmethod
    def _entry_float(entry: customtkinter.CTkEntry):
        """Returns the entry as a float, or None if it's blank. Raises ValueError if it's not a number."""
        text = entry.get().strip()
        return float(text) if text else None

    def routine_start(self):

        # Read the entries: blank ones become None so the routine uses its defaults
        try:
            focus_position = self._entry_float(self.routine_focus_position_entry)
            distance = self._entry_float(self.routine_sweep_offset_entry)
            velocity_for_xy = self._entry_float(self.routine_velocity_xy_entry)
            acceleration_for_xy = self._entry_float(self.routine_acceleration_xy_entry)
            velocity_for_z = self._entry_float(self.routine_velocity_z_entry)
            acceleration_for_z = self._entry_float(self.routine_acceleration_z_entry)
        except ValueError as e:
            print(f"Routine not started, a value is not a number: {e}")
            return

        # Path as text; quotes are removed in case it was pasted with "Copy as path"
        templates_path = self.routine_template_path_entry.get().strip().strip('"') or None

        if self.culture is None:
            print(f"Routine start pressed: focus {focus_position}, distance {distance}, templates {templates_path}, "
                  f"XY vel {velocity_for_xy} acc {acceleration_for_xy}, Z vel {velocity_for_z} acc {acceleration_for_z}")
            return

        test_sweep_one_cycle(
            self.culture,
            focus_position=focus_position,
            distance=distance,
            templates_path=templates_path,
            velocity_for_xy=velocity_for_xy,
            acceleration_for_xy=acceleration_for_xy,
            velocity_for_z=velocity_for_z,
            acceleration_for_z=acceleration_for_z,
        )

# Camera functions
    def camera_start_stop_stream(self):
        if self.culture is not None and not self.culture.camera.is_streaming:
            self.culture.camera.show_stream()
            self.cam_start_stop_stream_btn.configure(text="Stop stream", fg_color=self.red)
        elif self.culture is not None and self.culture.camera.is_streaming:
            self.culture.camera.stop_stream()
            self.cam_start_stop_stream_btn.configure(text="Start stream", fg_color=self.green)
        else:
            print("Start stream button pressed")

    def camera_set_exp_time(self):

        # Read and validate the entry (a number greater than 0, in µs)
        text = self.cam_exp_time_entry.get()
        try:
            exposure_time = float(text)
        except ValueError:
            print(f"Exposure time not valid: '{text}'")
            return
        if exposure_time <= 0:
            print(f"Exposure time not valid: {exposure_time} (must be greater than 0)")
            return

        if self.culture is None:
            print(f"Set exp time pressed ({exposure_time} µs)")
            return

        # Set it and show the value the camera actually applied
        try:
            self.culture.camera.exposure_time = exposure_time
            self.cam_exp_time_label.configure(text=f"Exp time: {self.culture.camera.exposure_time:.0f} µs")
        except Exception as e:
            print(f"Could not set exposure time to {exposure_time}: {e}")

    def camera_set_gain(self):

        # Read and validate the entry (a number of 0 or more, in dB)
        text = self.cam_gain_entry.get()
        try:
            gain = float(text)
        except ValueError:
            print(f"Gain not valid: '{text}'")
            return
        if gain < 0:
            print(f"Gain not valid: {gain} (must be 0 or more)")
            return

        if self.culture is None:
            print(f"Set gain pressed ({gain} dB)")
            return

        # Set it and show the value the camera actually applied
        try:
            self.culture.camera.gain = gain
            self.cam_gain_label.configure(text=f"Gain: {self.culture.camera.gain:.2f} dB")
        except Exception as e:
            print(f"Could not set gain to {gain}: {e}")

    def camera_set_roi(self):

        # Read the entry and remove any brackets at the ends: [ ] { } ( ) in any combination
        text = self.cam_roi_entry.get()
        parts = text.strip().strip("[](){} ").split(",")

        # Validate: exactly 4 integers -> width, height, x offset, y offset
        try:
            roi = [int(part.strip()) for part in parts]
        except ValueError:
            print(f"ROI not valid: '{text}' (format: width, height, x offset, y offset)")
            return
        if len(roi) != 4 or roi[0] <= 0 or roi[1] <= 0 or roi[2] < 0 or roi[3] < 0:
            print(f"ROI not valid: '{text}' (needs 4 integers, width and height > 0, offsets >= 0)")
            return

        if self.culture is None:
            print(f"Set ROI pressed ({roi})")
            return

        # Set it and show the ROI the camera actually applied (it may adjust it to valid increments)
        try:
            self.culture.camera.ROI = roi
            self.cam_roi_label.configure(text=f"ROI: {self.culture.camera.ROI}")
        except Exception as e:
            print(f"Could not set ROI to {roi}: {e}")

    def camera_focus_up(self):
        if self.culture is not None:
            self.culture.z_motor.move_relative(self.cam_focus_step_size)
        else:
            print("Focus up pressed")

    def camera_focus_down(self):
        if self.culture is not None:
            self.culture.z_motor.move_relative(-self.cam_focus_step_size)
        else:
            print("Focus up pressed")

    def camera_update_settings(self):
        if self.culture is None:
            print("Update settings pressed")
            return

        camera = self.culture.camera

        # (label, label prefix, function that reads the value, how to format it)
        settings = [
            (self.cam_exp_time_label, "Exp time", lambda: camera.exposure_time, lambda v: f"{v:.0f} µs"),
            (self.cam_gain_label, "Gain", lambda: camera.gain, lambda v: f"{v:.2f} dB"),
            (self.cam_roi_label, "ROI", lambda: camera.ROI, lambda v: f"{v}"),
            (self.cam_focus_pos_label, "Focus pos", lambda: self.culture.z_motor.get_position(), lambda v: f"{v:.3f}"),
            (self.cam_fps_label, "FPS", lambda: camera.framerate, lambda v: f"{v:.2f}"),
        ]

        # Read each value on its own, so one failure doesn't stop the others from updating
        for label, name, read, fmt in settings:
            try:
                value = read()
                text = fmt(value) if value is not None else "-"
            except Exception as e:
                print(f"Could not read {name}: {e}")
                text = "error"
            label.configure(text=f"{name}: {text}")

    def camera_set_focus_step_size(self):

        # Read and validate the entry (a number greater than 0)
        text = self.cam_focus_step_entry.get()
        try:
            step_size = float(text)
        except ValueError:
            print(f"Focus step size not valid: '{text}'")
            return
        if step_size <= 0:
            print(f"Focus step size not valid: {step_size} (must be greater than 0)")
            return

        # Store it (used by Focus ↑ / ⬇ Focus) and show it in the label
        self.cam_focus_step_size = step_size
        self.cam_focus_step_label.configure(text=f"Focus step size: {self.cam_focus_step_size}")

    def camera_save_frame(self):
        if self.culture is not None:
            try:
                frame = self.culture.camera.get_frame()
                if frame is None:
                    print("Frame is None, not saving...")
                    return
                # Timestamp down to milliseconds so every press creates a new file
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                file_name = f"Frame_{timestamp}.png"
                if imwrite(file_name, frame):
                    print(f"Frame saved as {file_name}")
                else:
                    print(f"Couldn't save image as {file_name}")
            except Exception as e:
                print(f"Couldn't save image: {e}")


# Stage functions
    def _stage_go_to(self, motor, entry: customtkinter.CTkEntry, axis_name: str):
        """Reads a position from entry, checks it's a number inside the motor's travel range and moves there."""

        # Read and validate the entry (a number)
        text = entry.get()
        try:
            position = float(text)
        except ValueError:
            print(f"{axis_name} position not valid: '{text}'")
            return

        if self.culture is None:
            print(f"Go to {axis_name} pressed ({position})")
            return

        try:
            # Check it's inside the travel range of the motor
            lowest, highest = motor.get_travel_range()
            if not lowest <= position <= highest:
                print(f"{axis_name} position not valid: {position} (range {lowest:.3f} - {highest:.3f})")
                return

            # Move and update the stage labels with the new position
            motor.move_absolute(position)
            self.stage_update_settings()
        except Exception as e:
            print(f"Could not move {axis_name} to {position}: {e}")

    def stage_move_left(self):
        if self.culture is not None:
            self.culture.x_motor.move_relative(-self.stage_step_size)
        else:
            print("Stage left pressed")

    def stage_move_up(self):
        if self.culture is not None:
            self.culture.y_motor.move_relative(-self.stage_step_size)
        else:
            print("Stage up pressed")

    def stage_move_right(self):
        if self.culture is not None:
            self.culture.x_motor.move_relative(self.stage_step_size)
        else:
            print("Stage right pressed")

    def stage_move_down(self):
        if self.culture is not None:
            self.culture.y_motor.move_relative(self.stage_step_size)
        else:
            print("Stage down pressed")

    def stage_set_step_size(self):
        # Read and validate the entry (a number greater than 0)
        text = self.stage_step_size_entry.get()
        try:
            step_size = float(text)
        except ValueError:
            print(f"Stage step size not valid: '{text}'")
            return
        if step_size <= 0:
            print(f"Stage step size not valid: {step_size} (must be greater than 0)")
            return

        # Store it 
        self.stage_step_size = step_size
        self.stage_step_size_label.configure(text=f"Step size: {self.stage_step_size}")

    def stage_go_to_x(self):
        self._stage_go_to(self.culture.x_motor if self.culture else None, self.stage_x_position_entry, "X")

    def stage_go_to_y(self):
        self._stage_go_to(self.culture.y_motor if self.culture else None, self.stage_y_position_entry, "Y")

    def stage_go_to_well_1(self):
        if self.culture is None:
            print("Go to Well 1 pressed")
            return

        # Move to well 1 and update the stage labels with the new position
        try:
            self.culture.move_xy_to(self.culture.dish.well[0])
            self.stage_update_settings()
        except Exception as e:
            print(f"Could not move to Well 1: {e}")

    def stage_update_settings(self):
        if self.culture is None:
            print("Stage update settings pressed")
            return

        # (label, label prefix, function that reads the value)
        settings = [
            (self.stage_x_pose_label, "X pose", self.culture.x_motor.get_position),
            (self.stage_y_pose_label, "Y pose", self.culture.y_motor.get_position),
        ]

        # Read each value on its own, so one failure doesn't stop the other from updating
        for label, name, read in settings:
            try:
                text = f"{read():.3f}"
            except Exception as e:
                print(f"Could not read {name}: {e}")
                text = "error"
            label.configure(text=f"{name}: {text}")

        self.stage_step_size_label.configure(text=f"Step size: {self.stage_step_size}")
