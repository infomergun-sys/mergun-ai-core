"""Shared paths, configurable through environment variables.

MERGUN_PROJECT_DIR  project folder (default: the folder holding this file)
MERGUN_PYTHON       Python interpreter for compile/test checks (default: the running one)
MERGUN_COMFYUI_DIR  ComfyUI portable folder used by mergun_studio.py
                    (default: D:/AI/ComfyUI_windows_portable)
"""
import os
import sys
from pathlib import Path

PROJECT_DIR = Path(
    os.getenv("MERGUN_PROJECT_DIR") or Path(__file__).resolve().parent
).resolve()
PYTHON_EXE = Path(os.getenv("MERGUN_PYTHON") or sys.executable)
COMFYUI_DIR = Path(os.getenv("MERGUN_COMFYUI_DIR") or "D:/AI/ComfyUI_windows_portable")
