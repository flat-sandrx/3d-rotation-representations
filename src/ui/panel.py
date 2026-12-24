"""Control panel widgets for the Open3D viewer."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import get_args

import numpy as np
import open3d.visualization.gui as gui

from core.interpolation import InterpolationMethod
from core.rotations import EulerOrder, RotationKind
from viz.coordinates import HANDEDNESS_OPTIONS, UP_AXES, Z_UP, CoordinateSystem

OnBool = Callable[[bool], None]
OnCoordinateSystem = Callable[[CoordinateSystem], None]
OnVec3 = Callable[[np.ndarray], None]
OnRotation = Callable[[RotationKind, np.ndarray, EulerOrder], None]
OnRotationMode = Callable[[RotationKind, EulerOrder], np.ndarray]
OnNeedsLayout = Callable[[], None]
OnVoid = Callable[[], None]
OnFloat = Callable[[float], None]
OnInterpMethod = Callable[[InterpolationMethod], None]

EULER_LABELS: dict[str, EulerOrder] = {
    f"Euler {o.upper()}": o for o in get_args(EulerOrder)
}
ROTATION_LABELS = tuple(EULER_LABELS) + ("Axis-Angle", "Quaternion")
ROTATION_FIELDS = {
    "euler": (("X", 0.0), ("Y", 0.0), ("Z", 0.0)),
    "axis-angle": (("Ax", 0.0), ("Ay", 0.0), ("Az", 1.0), ("Angle", 0.0)),
    "quaternion": (("W", 1.0), ("X", 0.0), ("Y", 0.0), ("Z", 0.0)),
}
INTERP_METHOD_LABELS: dict[str, InterpolationMethod] = {
    "Euler lerp": "euler",
    "Axis-angle lerp": "axis-angle",
    "Quaternion slerp": "slerp",
}
INTERP_METHOD_BY_KIND: dict[RotationKind, str] = {
    "euler": "Euler lerp",
    "axis-angle": "Axis-angle lerp",
    "quaternion": "Quaternion slerp",
}
DURATION_MIN = 0.25
DURATION_MAX = 12.0


class ControlPanel:
    """Scrollable control panel for viewer settings."""

    def __init__(
        self,
        window: gui.Window,
        *,
        show_grid: bool = False,
        show_gimbal: bool = True,
        show_local_axes: bool = True,
        show_rotation_path: bool = True,
        coordinate_system: CoordinateSystem = Z_UP,
        translation: Sequence[float] = (0.0, 0.0, 0.0),
        rotation_label: str = "Euler XYZ",
        on_show_grid: OnBool | None = None,
        on_show_gimbal: OnBool | None = None,
        on_show_local_axes: OnBool | None = None,
        on_show_rotation_path: OnBool | None = None,
        on_coordinate_system: OnCoordinateSystem | None = None,
        on_translation: OnVec3 | None = None,
        on_rotation: OnRotation | None = None,
        on_rotation_mode: OnRotationMode | None = None,
        on_needs_layout: OnNeedsLayout | None = None,
        on_capture_start: OnVoid | None = None,
        on_capture_end: OnVoid | None = None,
        on_interp_method: OnInterpMethod | None = None,
        on_play_toggle: OnVoid | None = None,
        on_interp_t: OnFloat | None = None,
        on_interp_duration: OnFloat | None = None,
    ) -> None:
        """
        Parameters
        ----------
        window :
            Parent window (used for theme metrics).
        show_grid :
            Initial Show Grid checkbox state.
        show_gimbal :
            Initial Show Gimbal checkbox state.
        show_local_axes :
            Initial Show Local Axes checkbox state.
        show_rotation_path :
            Initial Show Rotation Path checkbox state.
        coordinate_system :
            Initial up-axis and handedness.
        translation :
            Initial model translation [x, y, z].
        rotation_label :
            Initial label from ROTATION_LABELS.
        on_show_grid, on_show_gimbal, on_show_local_axes, on_show_rotation_path,
        on_coordinate_system, on_translation, on_rotation :
            Change callbacks.
        on_rotation_mode :
            Mode-change callback returning converted parameter values.
        on_needs_layout :
            Called when panel preferred size may change.
        on_capture_start, on_capture_end :
            Snapshot the current orientation as an interpolation endpoint.
        on_interp_method :
            Interpolation method callback.
        on_play_toggle :
            Play or pause the current interpolation clip.
        on_interp_t, on_interp_duration :
            Timeline and duration callbacks.
        """
        self.on_show_grid = on_show_grid
        self.on_show_gimbal = on_show_gimbal
        self.on_show_local_axes = on_show_local_axes
        self.on_show_rotation_path = on_show_rotation_path
        self.on_coordinate_system = on_coordinate_system
        self.on_translation = on_translation
        self.on_rotation = on_rotation
        self.on_rotation_mode = on_rotation_mode
        self.on_needs_layout = on_needs_layout
        self.on_capture_start = on_capture_start
        self.on_capture_end = on_capture_end
        self.on_interp_method = on_interp_method
        self.on_play_toggle = on_play_toggle
        self.on_interp_t = on_interp_t
        self.on_interp_duration = on_interp_duration
        self._programmatic_t: float | None = 0.0
        self.coordinate_system = coordinate_system
        self.euler_order: EulerOrder = (
            EULER_LABELS[rotation_label] if rotation_label in EULER_LABELS else "xyz"
        )
        self.em = window.theme.font_size

        margins = gui.Margins(0.6 * self.em, 0.6 * self.em, 0.6 * self.em, 0.6 * self.em)
        self.widget = gui.ScrollableVert(0.6 * self.em, margins)
        self.widget.background_color = gui.Color(0.18, 0.18, 0.20, 0.94)
        title = gui.Label("Controls")
        title.text_color = gui.Color(0.9, 0.9, 0.92)
        self.widget.add_child(title)

        sm = gui.Margins(0.4 * self.em, 0.3 * self.em, 0.4 * self.em, 0.3 * self.em)
        sp = 0.4 * self.em

        display = gui.CollapsableVert("Display", sp, sm)
        grid_cb = gui.Checkbox("Show Grid")
        grid_cb.checked = show_grid
        grid_cb.set_on_checked(self.on_show_grid_changed)
        display.add_child(grid_cb)
        gimbal_cb = gui.Checkbox("Show Gimbal")
        gimbal_cb.checked = show_gimbal
        gimbal_cb.set_on_checked(self.on_show_gimbal_changed)
        display.add_child(gimbal_cb)
        local_axes_cb = gui.Checkbox("Show Local Axes")
        local_axes_cb.checked = show_local_axes
        local_axes_cb.set_on_checked(self.on_show_local_axes_changed)
        display.add_child(local_axes_cb)
        path_cb = gui.Checkbox("Show Rotation Path")
        path_cb.checked = show_rotation_path
        path_cb.set_on_checked(self.on_show_rotation_path_changed)
        display.add_child(path_cb)
        self.widget.add_child(display)

        coords = gui.CollapsableVert("Coordinate System", sp, sm)
        self.up_combo = self.add_combo(
            coords, "Up axis", UP_AXES, coordinate_system.up_axis, self.on_coords_changed
        )
        self.hand_combo = self.add_combo(
            coords,
            "Handedness",
            HANDEDNESS_OPTIONS,
            coordinate_system.handedness,
            self.on_coords_changed,
        )
        self.widget.add_child(coords)

        xf = gui.CollapsableVert("Transformation", sp, sm)
        xf.add_child(gui.Label("Translation"))
        self.translation_edits = {
            a: self.add_number(xf, a.upper(), float(translation[i]), self.on_translation_changed)
            for i, a in enumerate("xyz")
        }
        xf.add_child(gui.Label("Rotation"))
        self.rotation_combo = self.add_combo(
            xf, "Mode", ROTATION_LABELS, rotation_label, self.on_rotation_mode_changed
        )
        self.rotation_groups: dict[str, gui.Vert] = {}
        self.rotation_edits: dict[str, dict[str, gui.NumberEdit]] = {}
        for kind, fields in ROTATION_FIELDS.items():
            group = gui.Vert(0.25 * self.em, gui.Margins(0, 0, 0, 0))
            edits = {
                name: self.add_number(group, name, val, self.on_rotation_value_changed)
                for name, val in fields
            }
            xf.add_child(group)
            self.rotation_groups[kind] = group
            self.rotation_edits[kind] = edits
        self.widget.add_child(xf)

        interp = gui.CollapsableVert("Rotation interpolation", sp, sm)
        capture_row = gui.Horiz(0.25 * self.em, gui.Margins(0, 0, 0, 0))
        start_btn = gui.Button("Capture Start")
        start_btn.set_on_clicked(self.on_capture_start_clicked)
        end_btn = gui.Button("Capture End")
        end_btn.set_on_clicked(self.on_capture_end_clicked)
        capture_row.add_child(start_btn)
        capture_row.add_child(end_btn)
        interp.add_child(capture_row)
        self.interp_method_combo = self.add_combo(
            interp,
            "Method",
            tuple(INTERP_METHOD_LABELS),
            self.method_label_for_rotation(rotation_label),
            self.on_interp_method_changed,
        )
        play_row = gui.Horiz(0.25 * self.em, gui.Margins(0, 0, 0, 0))
        self.play_button = gui.Button("Play")
        self.play_button.set_on_clicked(self.on_play_clicked)
        play_row.add_child(self.play_button)
        interp.add_child(play_row)
        self.t_slider = self.add_slider(interp, "t", 0.0, 0.0, 1.0, self.on_interp_t_changed)
        self.duration_slider = self.add_slider(
            interp, "Duration", 2.0, DURATION_MIN, DURATION_MAX, self.on_interp_duration_changed
        )
        self.widget.add_child(interp)

        initial_kind, _ = self.selected_rotation()
        for k, group in self.rotation_groups.items():
            group.visible = k == initial_kind

    def add_combo(
        self,
        parent: gui.Widget,
        label: str,
        options: Sequence[str],
        selected: str,
        on_changed: Callable[[str, int], None],
    ) -> gui.Combobox:
        """Add a labeled combobox."""
        parent.add_child(gui.Label(label))
        combo = gui.Combobox()
        for option in options:
            combo.add_item(option)
        combo.selected_index = list(options).index(selected)
        combo.set_on_selection_changed(on_changed)
        parent.add_child(combo)
        return combo

    def add_number(
        self,
        parent: gui.Widget,
        label: str,
        value: float,
        on_changed: Callable[[float], None],
    ) -> gui.NumberEdit:
        """Add a labeled NumberEdit row."""
        row = gui.Horiz(0.25 * self.em, gui.Margins(0, 0, 0, 0))
        row.add_child(gui.Label(label))
        row.add_stretch()
        edit = gui.NumberEdit(gui.NumberEdit.DOUBLE)
        edit.set_preferred_width(int(7 * self.em))
        edit.set_value(value)
        edit.set_on_value_changed(on_changed)
        row.add_child(edit)
        parent.add_child(row)
        return edit

    def add_slider(
        self,
        parent: gui.Widget,
        label: str,
        value: float,
        minimum: float,
        maximum: float,
        on_changed: Callable[[float], None],
    ) -> gui.Slider:
        """Add a labeled double slider."""
        parent.add_child(gui.Label(label))
        slider = gui.Slider(gui.Slider.DOUBLE)
        slider.set_limits(minimum, maximum)
        slider.double_value = value
        slider.set_on_value_changed(on_changed)
        parent.add_child(slider)
        return slider

    def layout(self, content: gui.Rect, context: gui.LayoutContext) -> None:
        """Position the panel in the window content rect."""
        preferred = self.widget.calc_preferred_size(context, gui.Widget.Constraints())
        width = min(int(preferred.width), content.width)
        height = min(int(preferred.height), content.height)
        self.widget.frame = gui.Rect(
            content.get_right() - width, content.y, width, height
        )

    def set_rotation_values(self, kind: RotationKind, values: np.ndarray) -> None:
        """Write parameter values into the NumberEdits for kind."""
        fields = ROTATION_FIELDS[kind]
        edits = self.rotation_edits[kind]
        for (name, _), value in zip(fields, np.asarray(values, dtype=np.float64)):
            edits[name].set_value(float(value))

    def set_interp_t(self, t: float) -> None:
        """Write the interpolation timeline without treating it as a user scrub."""
        self._programmatic_t = float(t)
        self.t_slider.double_value = self._programmatic_t

    def set_interp_duration(self, duration: float) -> None:
        """Write the duration slider, clamped to the slider limits."""
        self.duration_slider.double_value = float(np.clip(duration, DURATION_MIN, DURATION_MAX))

    def set_playing(self, playing: bool) -> None:
        """Update the Play/Pause button label."""
        self.play_button.text = "Pause" if playing else "Play"

    def interpolation_method(self) -> InterpolationMethod:
        """Return the selected interpolation method."""
        return INTERP_METHOD_LABELS[self.interp_method_combo.selected_text]

    def interpolation_order(self) -> EulerOrder:
        """Return the Euler order from the current Mode selection."""
        _, order = self.selected_rotation()
        return order

    def method_label_for_rotation(self, rotation_label: str) -> str:
        """Return the interpolation method label paired with a Mode label."""
        if rotation_label in EULER_LABELS:
            return INTERP_METHOD_BY_KIND["euler"]
        if rotation_label == "Axis-Angle":
            return INTERP_METHOD_BY_KIND["axis-angle"]
        return INTERP_METHOD_BY_KIND["quaternion"]

    def mode_label_for_method(self, method: InterpolationMethod) -> str:
        """Return the Mode label paired with an interpolation method."""
        if method == "euler":
            return f"Euler {self.euler_order.upper()}"
        if method == "axis-angle":
            return "Axis-Angle"
        return "Quaternion"

    def set_combo_text(self, combo: gui.Combobox, options: Sequence[str], text: str) -> None:
        """Select a combobox item without relying on a selection callback."""
        combo.selected_index = list(options).index(text)

    def on_show_grid_changed(self, checked: bool) -> None:
        if self.on_show_grid is not None:
            self.on_show_grid(checked)

    def on_show_gimbal_changed(self, checked: bool) -> None:
        if self.on_show_gimbal is not None:
            self.on_show_gimbal(checked)

    def on_show_local_axes_changed(self, checked: bool) -> None:
        if self.on_show_local_axes is not None:
            self.on_show_local_axes(checked)

    def on_show_rotation_path_changed(self, checked: bool) -> None:
        if self.on_show_rotation_path is not None:
            self.on_show_rotation_path(checked)

    def on_coords_changed(self, _text: str, _index: int) -> None:
        self.coordinate_system = CoordinateSystem(
            up_axis=self.up_combo.selected_text,  # type: ignore[arg-type]
            handedness=self.hand_combo.selected_text,  # type: ignore[arg-type]
        )
        if self.on_coordinate_system is not None:
            self.on_coordinate_system(self.coordinate_system)

    def on_translation_changed(self, _value: float) -> None:
        if self.on_translation is not None:
            self.on_translation(
                np.array(
                    [self.translation_edits[a].double_value for a in "xyz"],
                    dtype=np.float64,
                )
            )

    def selected_rotation(self) -> tuple[RotationKind, EulerOrder]:
        """Return (kind, order) for the current Mode combobox selection."""
        label = self.rotation_combo.selected_text
        if label in EULER_LABELS:
            self.euler_order = EULER_LABELS[label]
            return "euler", self.euler_order
        if label == "Axis-Angle":
            return "axis-angle", self.euler_order
        return "quaternion", self.euler_order

    def apply_mode_selection(self) -> None:
        """Show the fields for the current Mode and convert the orientation."""
        kind, order = self.selected_rotation()
        for k, group in self.rotation_groups.items():
            group.visible = k == kind
        if self.on_needs_layout is not None:
            self.on_needs_layout()
        if self.on_rotation_mode is not None:
            self.set_rotation_values(kind, self.on_rotation_mode(kind, order))
        elif self.on_rotation is not None:
            fields = ROTATION_FIELDS[kind]
            edits = self.rotation_edits[kind]
            self.on_rotation(
                kind,
                np.array([edits[name].double_value for name, _ in fields], dtype=np.float64),
                order,
            )

    def sync_interp_from_mode(self) -> None:
        """Match Method to the current Mode."""
        kind, _order = self.selected_rotation()
        method_label = INTERP_METHOD_BY_KIND[kind]
        if self.interp_method_combo.selected_text == method_label:
            return
        self.set_combo_text(
            self.interp_method_combo, tuple(INTERP_METHOD_LABELS), method_label
        )
        if self.on_interp_method is not None:
            self.on_interp_method(self.interpolation_method())

    def sync_mode_from_method(self) -> None:
        """Match Mode to the current interpolation method."""
        label = self.mode_label_for_method(self.interpolation_method())
        if self.rotation_combo.selected_text == label:
            return
        self.set_combo_text(self.rotation_combo, ROTATION_LABELS, label)
        self.apply_mode_selection()

    def on_rotation_mode_changed(self, _text: str, _index: int) -> None:
        self.apply_mode_selection()
        self.sync_interp_from_mode()

    def on_rotation_value_changed(self, _value: float) -> None:
        if self.on_rotation is None:
            return
        kind, order = self.selected_rotation()
        fields = ROTATION_FIELDS[kind]
        edits = self.rotation_edits[kind]
        self.on_rotation(
            kind,
            np.array([edits[name].double_value for name, _ in fields], dtype=np.float64),
            order,
        )

    def on_capture_start_clicked(self) -> None:
        if self.on_capture_start is not None:
            self.on_capture_start()

    def on_capture_end_clicked(self) -> None:
        if self.on_capture_end is not None:
            self.on_capture_end()

    def on_interp_method_changed(self, _text: str, _index: int) -> None:
        self.sync_mode_from_method()
        if self.on_interp_method is not None:
            self.on_interp_method(self.interpolation_method())

    def on_play_clicked(self) -> None:
        if self.on_play_toggle is not None:
            self.on_play_toggle()

    def on_interp_t_changed(self, value: float) -> None:
        value = float(value)
        # Open3D delivers slider callbacks after programmatic writes, often
        # coalesced to the latest value. Those echoes are not user scrubs.
        if self._programmatic_t is not None and abs(value - self._programmatic_t) <= 1e-5:
            return
        if self.on_interp_t is not None:
            self.on_interp_t(value)

    def on_interp_duration_changed(self, value: float) -> None:
        if self.on_interp_duration is not None:
            self.on_interp_duration(float(value))
