"""
Focused Spatial AI Research Lab
A practical implementation of spatial reasoning using Nous Atropos infrastructure.

Core focus: Warehouse robot coordination and multi-agent spatial reasoning.
"""

__version__ = "0.1.0"
__author__ = "Spatial AI Research Lab"

from importlib import import_module

_EXPORT_MODULES = {
    "WarehouseSpatialEnvironment": ".environments",
    "MultiAgentCoordinator": ".coordination",
    "SpatialMetrics": ".evaluation",
}
__all__ = list(_EXPORT_MODULES)


def __getattr__(name: str):
    # Planning and analysis can run without importing the simulator's RL dependencies.
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
