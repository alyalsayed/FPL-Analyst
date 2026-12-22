"""Streamlit AI-Powered Fantasy Premier League (FPL) Analytics Dashboard.

Entrypoint shim delegating to src/fpl_analyst/app/streamlit_app.py.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

# Ensure project root and src are in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
for p in (ROOT_DIR, SRC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

target_file = SRC_DIR / "fpl_analyst" / "app" / "streamlit_app.py"
runpy.run_path(str(target_file), run_name="__main__")
