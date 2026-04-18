"""
CPL Cricket Win Prediction — Shared Utility Package
====================================================

Reusable modules for the COMP6940 project.

Modules
-------
data_loader     : Canonical CSV loading, dtype coercion, filtering.
franchise_home  : Static CPL franchise → home venue mapping.
temporal_split  : Deterministic train/test splitting by date.
metrics         : Brier decomposition, reliability diagrams, calibration.
elo             : Sequential team Elo rating computation.
dls             : Simplified Duckworth–Lewis–Stern implementation.

Author: COMP6940 Group Project, January 2026
"""

__version__ = "1.0.0"
