"""
Path normalization for COCO Tools nodes.

These helpers are called at node entry points -- the arguments of the node
methods and of IS_CHANGED -- so that the rest of the code only ever sees one
canonical spelling of a path.
"""

import os
import re

__all__ = [
    "MIN_PADDING",
    "normalize_separators",
    "normalize_frame_pattern",
    "split_last_component",
]

# Smallest padding width a frame pattern may declare. A width of one would make
# "#" ambiguous with the literal character, and would force a glob of "*"
# against a regex of \d{1}: seq_0001.exr would be found and then rejected,
# which is the silent-failure shape this module exists to remove.
MIN_PADDING = 2

_PRINTF_FRAME_RE = re.compile(r"%(\d*)d")


def split_last_component(path: str):
    """Split off the last path component, keeping the separator with the head.

    Done by hand rather than with os.path.split so that reassembly is a plain
    concatenation: os.path.join would invent a separator of its own.
    """
    positions = [path.rfind(os.sep)]
    if os.altsep:
        positions.append(path.rfind(os.altsep))
    index = max(positions)
    return path[:index + 1], path[index + 1:]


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


def normalize_frame_pattern(path: str) -> str:
    """Rewrite printf frame tokens to the internal "#" spelling.

    "%04d" becomes "####", "%02d" becomes "##". Only the last path component is
    rewritten: frame numbers live in the filename, and a folder name may
    legitimately contain a "%".

    Raises ValueError for a bare "%d" or any width below MIN_PADDING. An escaped
    "%%" is not recognised and is left as is.
    """
    if not path or "%" not in path:
        return path

    head, tail = split_last_component(path)

    def _to_hashes(match):
        width = int(match.group(1)) if match.group(1) else 0
        if width < MIN_PADDING:
            raise ValueError(
                f"Frame pattern '{match.group(0)}' is not supported: the padding "
                f"width must be at least {MIN_PADDING}. "
                f"Use '####' or '%04d' for four digits."
            )
        return "#" * width

    return head + _PRINTF_FRAME_RE.sub(_to_hashes, tail)
