"""Control panel widgets for the Open3D viewer."""

from __future__ import annotations

from collections.abc import Callable

import open3d.visualization.gui as gui

OnBool = Callable[[bool], None]


class ControlPanel:
    """Scrollable control panel for viewer settings."""

    def __init__(
        self,
        window: gui.Window,
        *,
        show_grid: bool = False,
        on_show_grid: OnBool | None = None,
    ) -> None:
        """
        Parameters
        ----------
        window :
            Parent window (used for theme metrics).
        show_grid :
            Initial state of the Show Grid checkbox.
        on_show_grid :
            Callback invoked when Show Grid changes.
        """
        self.on_show_grid = on_show_grid
        em = window.theme.font_size

        margins = gui.Margins(0.6 * em, 0.6 * em, 0.6 * em, 0.6 * em)
        self.widget = gui.ScrollableVert(0.6 * em, margins)
        self.widget.background_color = gui.Color(0.18, 0.18, 0.20, 0.94)

        title = gui.Label("Controls")
        title.text_color = gui.Color(0.9, 0.9, 0.92)
        self.widget.add_child(title)

        display = gui.CollapsableVert(
            "Display",
            0.4 * em,
            gui.Margins(0.4 * em, 0.3 * em, 0.4 * em, 0.3 * em),
        )
        show_grid_cb = gui.Checkbox("Show Grid")
        show_grid_cb.checked = show_grid
        show_grid_cb.set_on_checked(self.on_show_grid_checked)
        display.add_child(show_grid_cb)
        self.widget.add_child(display)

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
