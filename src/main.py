from __future__ import annotations

import open3d.visualization.gui as gui

from viz.app import App


def main() -> None:
    gui.Application.instance.initialize()
    App()
    gui.Application.instance.run()


if __name__ == "__main__":
    main()
