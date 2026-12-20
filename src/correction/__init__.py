"""Text correction utilities for TrOCR output."""

from src.correction.protection import (
    auto_detect_protected_terms,
    expand_official_abbreviations,
    protect_text,
)
from src.correction.vit5 import ControlledCorrector

__all__ = [
    "ControlledCorrector",
    "auto_detect_protected_terms",
    "expand_official_abbreviations",
    "protect_text",
]
