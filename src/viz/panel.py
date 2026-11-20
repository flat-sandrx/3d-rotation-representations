"""Control panel widgets for the Open3D viewer."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import open3d.visualization.gui as gui

from viz.coordinates import HANDEDNESS_OPTIONS, UP_AXES, Z_UP, CoordinateSystem

OnBool = Callable[[bool], None]
OnCoordinateSystem = Callable[[CoordinateSystem], None]


class ControlPanel:
    """Scrollable control panel for viewer settings."""

    def __init__(
        self,
        window: gui.Window,
        *,
        show_grid: bool = False,
        coordinate_system: CoordinateSystem = Z_UP,
        on_show_grid: OnBool | None = None,
        on_coordinate_system: OnCoordinateSystem | None = None,
    ) -> None:
        """
        Parameters
        ----------
        window :
            Parent window (used for theme metrics).
        show_grid :
            Initial state of the Show Grid checkbox.
        coordinate_system :
            Initial up-axis and handedness.
        on_show_grid :
            Callback invoked when Show Grid changes.
        on_coordinate_system :
            Callback invoked when the coordinate system changes.
        """
        self.on_show_grid = on_show_grid
        self.on_coordinate_system = on_coordinate_system
        self.coordinate_system = coordinate_system
        em = window.theme.font_size

        margins = gui.Margins(0.6 * em, 0.6 * em, 0.6 * em, 0.6 * em)
        self.widget = gui.ScrollableVert(0.6 * em, margins)
        self.widget.background_color = gui.Color(0.18, 0.18, 0.20, 0.94)

        title = gui.Label("Controls")
        title.text_color = gui.Color(0.9, 0.9, 0.92)
        self.widget.add_child(title)

        section_margins = gui.Margins(0.4 * em, 0.3 * em, 0.4 * em, 0.3 * em)

        display = gui.CollapsableVert("Display", 0.4 * em, section_margins)
        show_grid_cb = gui.Checkbox("Show Grid")
        show_grid_cb.checked = show_grid
        show_grid_cb.set_on_checked(self.on_show_grid_checked)
        display.add_child(show_grid_cb)
        self.widget.add_child(display)

        coordinates = gui.CollapsableVert("Coordinate System", 0.4 * em, section_margins)
        self.up_combo = self.add_labeled_combo(
            coordinates,
            "Up axis",
            UP_AXES,
            coordinate_system.up_axis,
        )
        self.hand_combo = self.add_labeled_combo(
            coordinates,
            "Handedness",
            HANDEDNESS_OPTIONS,
            coordinate_system.handedness,
        )
        self.widget.add_child(coordinates)

    def add_labeled_combo(
        self,
        parent: gui.Widget,
        label: str,
        options: Sequence[str],
        selected: str,
    ) -> gui.Combobox:
        parent.add_child(gui.Label(label))
        combo = gui.Combobox()
        for option in options:
            combo.add_item(option)
        combo.selected_index = list(options).index(selected)
        combo.set_on_selection_changed(self.on_coordinate_option_changed)
        parent.add_child(combo)
        return combo

    def layout(self, content: gui.Rect, context: gui.LayoutContext) -> None:
        """
        Position the panel within content.

        Parameters
        ----------
        content :
            Available content rectangle of the window.
        context :
            Layout context from the window.
        """
        preferred = self.widget.calc_preferred_size(context, gui.Widget.Constraints())
        width = min(int(preferred.width), content.width)
        height = min(int(preferred.height), content.height)
        self.widget.frame = gui.Rect(
            content.get_right() - width,
            content.y,
            width,
            height,
        )

    def on_show_grid_checked(self, checked: bool) -> None:
        """Forward the Show Grid checkbox state to on_show_grid."""
        if self.on_show_grid is not None:
            self.on_show_grid(checked)

    def on_coordinate_option_changed(self, _text: str, _index: int) -> None:
        """Rebuild the coordinate system from the Up axis and Handedness combos."""
        self.coordinate_system = CoordinateSystem(
            up_axis=self.up_combo.selected_text,  # type: ignore[arg-type]
            handedness=self.hand_combo.selected_text,  # type: ignore[arg-type]
        )
        if self.on_coordinate_system is not None:
            self.on_coordinate_system(self.coordinate_system)
