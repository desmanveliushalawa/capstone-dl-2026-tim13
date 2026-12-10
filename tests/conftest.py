"""Menyiapkan jalur impor untuk uji pemotong dan pemisah Sprint 2."""
from __future__ import annotations

import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(AKAR / "sprint" / "sprint-1"))
