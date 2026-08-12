"""
Path normalization for COCO Tools nodes.

These helpers are called at node entry points -- the arguments of the node
methods and of IS_CHANGED -- so that the rest of the code only ever sees one
canonical spelling of a path.
"""

import os

__all__ = ["normalize_separators"]


def normalize_separators(path: str) -> str:
    """Make "/" and "\\" interchangeable where the platform accepts both.

    On Windows os.altsep is "/", so every "/" becomes os.sep. This matters
    because glob rebuilds its results with os.path.join, which always uses
    os.sep: a pattern spelled with "/" would otherwise never match the paths
    glob hands back.

    On Linux and macOS os.altsep is None and the path is returned untouched --
    "\\" is a valid filename character there.
    """
    if not path or not os.altsep:
        return path
    return path.replace(os.altsep, os.sep)
