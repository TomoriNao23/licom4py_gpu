"""
File: __init__.py
Description: Package initialization for custom LICOM modules including
    exceptions, scheduling, and debug functionality.

Author: Chtholly <mengleshan@mail.iap.ac.cn>
Created: 2025-09-03
Updated: 2026-01-07
"""

from .exceptions import InitialError, NamelistError

__all__ = ["InitialError", "NamelistError", "Schedule"]


def __getattr__(name):
    if name == "Schedule":
        from .schedule import Schedule
        return Schedule
    raise AttributeError(name)
