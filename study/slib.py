"""Compatibility shim: the study scripts were written against a flat `slib` module.

The reusable implementation now lives in the top-level `valence_lens` package
(valence_lens/core.py). This shim keeps the study scripts working unchanged by
re-exporting everything from there. New code should import `valence_lens` directly.
"""
import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from valence_lens.core import *  # noqa: F401,F403
from valence_lens.core import _ids, _POS, _NEG, _SELF_REPORT, _CONTINUE_EXIT  # noqa: F401
