"""
Frame range scanning for the Auto frame range button.

Pure Python: no comfy, no aiohttp, no server. The route in server_routes.py is
a thin wrapper around scan_frame_range, so the whole of the logic stays
testable outside ComfyUI -- which is where tests/ runs.

Nothing here reads a pixel. The scan is one glob.glob inside
find_sequence_frames, so one directory enumeration, then one regex per name in
memory. Measured over SMB on a 137 frame plate: 1.1 ms cold, 0.7 ms warm,
against ~19 s to actually load those frames.
"""

import os
from typing import Dict, List, Optional

__all__ = ["scan_frame_range"]

from .sequence_utils import SequenceHandler

try:
    from .path_utils import (
        normalize_frame_pattern,
        normalize_separators,
        split_last_component,
    )
except ImportError:
    def normalize_frame_pattern(path):
        return path

    def normalize_separators(path):
        return path

    def split_last_component(path):
        index = max(path.rfind(os.sep), path.rfind(os.altsep) if os.altsep else -1)
        return path[:index + 1], path[index + 1:]


# How many gap intervals the one-line message carries before it gives up and
# says "and N more". The full list always travels in the "gaps" field, which is
# what the browser console prints.
_MESSAGE_GAP_LIMIT = 3


def _detect_step(numbers: List[int]) -> Optional[int]:
    """The constant spacing of the frames, or None when there is not one.

    Requires at least three frames. Two frames always look regular -- the
    'overflow' fixture, 9999 then 12345, would otherwise be reported as a
    tidy sequence on 2346s rather than as the hole it is.
    """
    if len(numbers) < 3:
        return None

    step = numbers[1] - numbers[0]
    for previous, current in zip(numbers, numbers[1:]):
        if current - previous != step:
            return None
    return step


def _gap_intervals(numbers: List[int]) -> List[List[int]]:
    """Missing frames between the first and the last, as [start, end] pairs.

    Intervals, never a list of numbers: 'overflow' spans 9999 to 12345 and
    would otherwise hand the UI 2345 entries to render.
    """
    gaps = []
    for previous, current in zip(numbers, numbers[1:]):
        if current > previous + 1:
            gaps.append([previous + 1, current - 1])
    return gaps


def _format_interval(interval: List[int]) -> str:
    start, end = interval
    return str(start) if start == end else "{}-{}".format(start, end)


def _format_gaps(gaps: List[List[int]]) -> str:
    shown = ", ".join(_format_interval(g) for g in gaps[:_MESSAGE_GAP_LIMIT])
    remaining = len(gaps) - _MESSAGE_GAP_LIMIT
    if remaining > 0:
        shown += ", and {} more".format(remaining)
    return shown


def _failure(message: str) -> Dict:
    return {"ok": False, "message": message}


def scan_frame_range(sequence_path: str) -> Dict:
    """Report the frame range a sequence pattern actually has on disk.

    Never raises: this answers an HTTP route, and a traceback there would give
    the user a 500 instead of a sentence telling them what to retype.

    On success:
        {"ok": True, "message": "137 frames, 1613-1749, no gap",
         "count": 137, "first": 1613, "last": 1749,
         "gaps": [], "missing_count": 0, "step_hint": 1}

    On failure:
        {"ok": False, "message": "..."}

    'gaps' is relative to 'step_hint' when a constant step was detected, so a
    plate shot on 2s reports a regular step rather than one hole per even
    frame. Without a constant step, gaps are the integers missing between the
    first and the last frame.
    """
    if not sequence_path or not str(sequence_path).strip():
        return _failure("Type a sequence path first.")

    try:
        # The two normalizations every node entry point does, in the same
        # order: '/' becomes os.sep, then '%04d' becomes '####'. The second
        # raises for a bare '%d' or any width below MIN_PADDING, and its
        # message already tells the user what to type instead -- relay it.
        path = normalize_frame_pattern(normalize_separators(str(sequence_path).strip()))
        head, tail = split_last_component(path)

        # Raises when the name carries more than one run of hashes.
        parsed = SequenceHandler.parse_frame_pattern(tail)
    except ValueError as e:
        return _failure(str(e))
    except Exception as e:
        return _failure("Could not read that path: {}".format(e))

    if parsed is None:
        return _failure(
            "No frame pattern in '{}': expected #### or %04d.".format(tail))

    # Checked before the glob: a mistyped folder must not read as an empty one.
    folder = head or "."
    if not os.path.isdir(folder):
        return _failure("Folder not found: {}".format(head or path))

    try:
        frames = SequenceHandler.find_sequence_frames(path)
    except Exception as e:
        return _failure("Scan failed: {}".format(e))

    if not frames:
        return _failure(
            "No file matches '{}': check the number of # against the files on "
            "disk (details in the ComfyUI console).".format(tail))

    # find_sequence_frames sorts by frame number, not by path.
    numbers = [number for number, _ in frames]
    first, last = numbers[0], numbers[-1]

    step_hint = _detect_step(numbers)
    gaps = [] if step_hint is not None else _gap_intervals(numbers)
    missing_count = sum(end - start + 1 for start, end in gaps)

    parts = ["{} frames".format(len(numbers)), "{}-{}".format(first, last)]
    regular_step = step_hint is not None and step_hint > 1
    if regular_step:
        parts.append("regular step {}".format(step_hint))
    if gaps:
        parts.append("{} missing ({})".format(missing_count, _format_gaps(gaps)))
    elif not regular_step:
        parts.append("no gap")

    return {
        "ok": True,
        "message": ", ".join(parts),
        "count": len(numbers),
        "first": first,
        "last": last,
        "gaps": gaps,
        "missing_count": missing_count,
        "step_hint": step_hint,
    }
