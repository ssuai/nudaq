"""Forwarding module: on a path from ``nudaq.alias_path()``, ``import cudaq`` gives nudaq."""
import sys

import nudaq

sys.modules[__name__] = nudaq
