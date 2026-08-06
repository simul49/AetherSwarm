"""
AetherSwarm Database Module
============================
MySQL connection pool, mission logging, node state persistence,
and spatial memory archival for post-mission analysis.
"""

from .connection import DatabaseManager, get_db_manager
from .models import (
    MissionLog, NodeState, SpatialRecord, TelemetrySnapshot,
    create_tables, drop_tables
)

__all__ = [
    "DatabaseManager", "get_db_manager",
    "MissionLog", "NodeState", "SpatialRecord", "TelemetrySnapshot",
    "create_tables", "drop_tables",
]
