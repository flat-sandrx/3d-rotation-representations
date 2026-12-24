from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import open3d.visualization.gui as gui

from ui.app import App


def main() -> None:
    gui.Application.instance.initialize()
    App()
    gui.Application.instance.run()


if __name__ == "__main__":
    main()
