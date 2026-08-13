"""
Sequence utilities for COCO Tools nodes

Handles image sequences declared with either spelling of a frame pattern,
#### or %04d, of any padding width from two digits up.
"""

import os
import glob
import re
import logging
from typing import List, Tuple, Dict, Optional

logger = logging.getLogger(__name__)

try:
    from .debug_utils import debug_log
except ImportError:
    # Use fallback function
    debug_log = lambda logger, level, simple_msg, verbose_msg=None, **kwargs: getattr(logger, level.lower())(simple_msg)

try:
    from .path_utils import (
        MIN_PADDING,
        normalize_frame_pattern,
        normalize_separators,
        split_last_component,
    )
except ImportError:
    MIN_PADDING = 2

    def normalize_frame_pattern(path):
        return path

    def normalize_separators(path):
        return path

    def split_last_component(path):
        index = max(path.rfind(os.sep), path.rfind(os.altsep) if os.altsep else -1)
        return path[:index + 1], path[index + 1:]


# A frame pattern is a run of at least MIN_PADDING hashes. A lone '#' is a
# legitimate filename character and is deliberately not a pattern.
_FRAME_RUN_RE = re.compile(r'#{%d,}' % MIN_PADDING)


class SequenceHandler:
    """Shared sequence handling functionality for loader and saver nodes"""

    @staticmethod
    def parse_frame_pattern(name: str):
        """Split a filename around its frame pattern.

        Returns (prefix, padding_width, suffix) for the single run of hashes,
        or None when the name carries no pattern.

        Raises ValueError when several runs are present: nothing would say which
        one carries the frame number. This is the single source of truth for
        pattern semantics, shared by the loaders and the saver so the two can
        never drift apart.
        """
        if not name:
            return None

        runs = list(_FRAME_RUN_RE.finditer(name))
        if not runs:
            return None
        if len(runs) > 1:
            found = ", ".join(repr(r.group(0)) for r in runs)
            raise ValueError(
                f"Ambiguous frame pattern in '{name}': found {len(runs)} patterns "
                f"({found}). Exactly one is required, so that the frame number "
                f"has a single place to go."
            )

        run = runs[0]
        return name[:run.start()], len(run.group(0)), name[run.end():]

    @staticmethod
    def detect_sequence_pattern(path: str) -> bool:
        """Detect if the filename carries a frame pattern (#### or %04d)

        Raises ValueError if the name carries several patterns.
        """
        if not path:
            return False
        _, tail = split_last_component(path)
        return SequenceHandler.parse_frame_pattern(tail) is not None

    @staticmethod
    def get_padding_from_template(template: str) -> int:
        """Extract padding length from a #### pattern"""
        _, tail = split_last_component(template or "")
        parsed = SequenceHandler.parse_frame_pattern(tail)
        if parsed:
            return parsed[1]
        return 4  # Default padding
    
    @staticmethod
    def replace_frame_number(filename: str, frame_number: int, padding_length: int = None) -> str:
        """
        Replace frame number in filename with proper padding
        
        Args:
            filename: Template filename carrying a #### placeholder
            frame_number: The frame number to insert
            padding_length: Number of digits to pad to (taken from the pattern if None)

        Returns:
            Filename with properly padded frame number, unchanged if it carries
            no pattern.

        Only the pattern of the last path component is substituted. Replacing
        every run of digits, as this used to, rewrote the digits of folder names
        and of the name itself: 'W:\\PROJ2024\\seqTruc01_AB-02.####.exr' became
        'W:\\PROJ0001\\seqTruc0001_AB-0001.0001.exr'.
        """
        head, tail = split_last_component(filename)
        parsed = SequenceHandler.parse_frame_pattern(tail)
        if parsed is None:
            return filename

        prefix, width, suffix = parsed
        if padding_length is None:
            padding_length = width

        return head + prefix + str(frame_number).zfill(padding_length) + suffix
    
    @staticmethod
    def extract_frame_number_from_path(file_path: str) -> Optional[int]:
        """Guess a frame number from a file path.

        Heuristic and easily fooled by any second run of digits: 'shot010.12345.exr'
        yields 10, not 12345. Kept for callers outside this repository; the
        sequence code reads the number from the pattern instead, via
        find_sequence_frames.
        """
        # Look for sequences of digits that could be frame numbers
        basename = os.path.basename(file_path)
        matches = re.findall(r'\d+', basename)
        
        # Take the last sequence of digits (usually the frame number)
        if matches:
            # Prioritize 3-4 digit numbers (common frame number lengths)
            for match in reversed(matches):
                if 3 <= len(match) <= 4:
                    return int(match)
            # Fall back to last number found
            return int(matches[-1])
        return None
    
    @staticmethod
    def find_sequence_frames(pattern_path: str) -> List[Tuple[int, str]]:
        """Find the files of a sequence, with their frame numbers.

        Returns (frame_number, path) pairs sorted by frame number. The number is
        read from the pattern itself rather than guessed, so names carrying
        several groups of digits -- 'seqTruc01_AB-02.0001.exr' -- resolve
        correctly.

        The declared padding is a minimum, as in Nuke, RV and ffmpeg: '####'
        also matches 'shot.12345.exr'. Insignificant zeros beyond the width are
        refused, so 'shot.012345.exr' is not part of a '####' sequence.
        """
        # Defensive: callers outside the nodes reach this directly. Both
        # normalizations are idempotent, so doing them again costs nothing and
        # keeps this entry point usable on its own.
        pattern_path = normalize_frame_pattern(normalize_separators(pattern_path))
        head, tail = split_last_component(pattern_path)

        parsed = SequenceHandler.parse_frame_pattern(tail)
        if parsed is None:
            logger.warning(
                f"No frame pattern in '{tail}': expected #### or %04d")
            return []
        prefix, width, suffix = parsed

        # Prefilter on the digits, then let the regex decide. Escaping the
        # directory too, so a folder named 'shot[1]' does not break the glob.
        glob_tail = glob.escape(tail).replace('#' * width, '[0-9]' * width + '*', 1)
        matching_files = glob.glob(glob.escape(head) + glob_tail)

        # Matched against the basename only, which is what makes the result
        # immune to separator style: the directory never enters the regex.
        name_regex = re.compile(
            re.escape(prefix)
            + r'(\d{%d}|[1-9]\d{%d,})' % (width, width)
            + re.escape(suffix)
        )

        frames = []
        rejected = []
        for file_path in matching_files:
            match = name_regex.fullmatch(os.path.basename(file_path))
            if match:
                frames.append((int(match.group(1)), file_path))
            else:
                rejected.append(file_path)

        frames.sort()
        SequenceHandler._report_match_outcome(pattern_path, frames, rejected)
        return frames

    @staticmethod
    def _report_match_outcome(pattern_path, frames, rejected):
        """Say out loud when files were dropped -- silence here hides a typo."""
        if not frames and not rejected:
            logger.warning(f"No file matches the pattern: {pattern_path}")
            return

        if rejected and not frames:
            logger.error(
                f"Every candidate was rejected for '{pattern_path}': "
                f"{len(rejected)} file(s) found but none has the declared "
                f"padding, e.g. '{os.path.basename(rejected[0])}'. "
                f"Check the number of # against the files on disk."
            )
            return

        if rejected:
            logger.warning(
                f"Partial match for '{pattern_path}': kept {len(frames)} file(s), "
                f"rejected {len(rejected)}, e.g. '{os.path.basename(rejected[0])}'. "
                f"A padding narrower than the files silently drops frames."
            )
            return

        debug_log(logger, "info", f"Found {len(frames)} sequence files",
                  f"Pattern: {pattern_path}, Found {len(frames)} files matching pattern")

    @staticmethod
    def find_sequence_files(pattern_path: str) -> List[str]:
        """Paths of a sequence, ordered by frame number.

        Ordering matters: the padding being a minimum, a lexicographic sort
        would place 'seq_12345.exr' before 'seq_9999.exr' and send the batch out
        of order without a word.
        """
        return [path for _, path in SequenceHandler.find_sequence_frames(pattern_path)]
    
    @staticmethod
    def extract_frame_numbers(file_paths: List[str]) -> List[Tuple[int, str]]:
        """Guess frame numbers from file paths, sorted by number.

        Inherits the fragility of extract_frame_number_from_path. Prefer
        find_sequence_frames, which reads the number from the pattern.
        """
        frame_info = []
        for file_path in file_paths:
            frame_num = SequenceHandler.extract_frame_number_from_path(file_path)
            if frame_num is not None:
                frame_info.append((frame_num, file_path))
        
        frame_info.sort()  # Sort by frame number
        return frame_info
    
    @staticmethod
    def generate_frame_paths(pattern_path: str, start_frame: int, end_frame: int, frame_step: int) -> List[str]:
        """Generate list of frame paths based on pattern and parameters using improved regex approach"""
        frame_paths = []
        
        current_frame = start_frame
        while current_frame <= end_frame:
            frame_path = SequenceHandler.replace_frame_number(pattern_path, current_frame)
            frame_paths.append(frame_path)
            current_frame += frame_step
        
        return frame_paths
    
    @staticmethod
    def select_sequence_frames(available_frames: List[Tuple[int, str]], start_frame: int, 
                             end_frame: int, frame_step: int) -> List[str]:
        """
        Select specific frames from available sequence based on parameters
        
        Args:
            available_frames: List of (frame_number, file_path) tuples
            start_frame: Starting frame number
            end_frame: Ending frame number
            frame_step: Step between frames
        
        Returns:
            List of selected file paths (strict selection - no fallbacks)
        """
        selected_frames = []
        
        # Generate expected frame numbers and find exact matches
        current_frame = start_frame
        while current_frame <= end_frame:
            # Find the exact matching frame
            found = False
            for frame_num, file_path in available_frames:
                if frame_num == current_frame:
                    selected_frames.append(file_path)
                    found = True
                    break
            
            # If frame not found, append None to maintain sequence positions
            if not found:
                selected_frames.append(None)
            
            current_frame += frame_step
        
        expected_count = len(range(start_frame, end_frame + 1, frame_step))
        debug_log(logger, "info", f"Selected {len([f for f in selected_frames if f is not None])} of {expected_count} frames", 
                 f"Selected {len([f for f in selected_frames if f is not None])} frames from {len(available_frames)} available " +
                 f"(start={start_frame}, end={end_frame}, step={frame_step})")
        
        return selected_frames
    
    @staticmethod
    def validate_sequence_parameters(start_frame: int, end_frame: int, frame_step: int) -> Tuple[int, int, int]:
        """Validate and sanitize sequence parameters"""
        # Ensure valid values - no fallback defaults
        if start_frame is None:
            raise ValueError("start_frame parameter is required and cannot be None. " +
                           "Make sure the node is in 'sequence' mode and the sequence widgets are visible.")
        if end_frame is None:
            raise ValueError("end_frame parameter is required and cannot be None. " +
                           "Make sure the node is in 'sequence' mode and the sequence widgets are visible.")
        if frame_step is None:
            raise ValueError("frame_step parameter is required and cannot be None. " +
                           "Make sure the node is in 'sequence' mode and the sequence widgets are visible.")
            
        start_frame = max(0, start_frame)
        end_frame = max(start_frame, end_frame)
        frame_step = max(1, frame_step)
        
        return start_frame, end_frame, frame_step
    
    @staticmethod
    def get_sequence_info(pattern_path: str) -> Dict:
        """Get information about an available sequence"""
        if not SequenceHandler.detect_sequence_pattern(pattern_path):
            return {"is_sequence": False}

        frame_info = SequenceHandler.find_sequence_frames(pattern_path)
        if not frame_info:
            return {"is_sequence": True, "available_frames": 0}

        frame_numbers = [fn for fn, fp in frame_info]

        return {
            "is_sequence": True,
            "available_frames": len(frame_info),
            "first_frame": min(frame_numbers) if frame_numbers else 0,
            "last_frame": max(frame_numbers) if frame_numbers else 0,
            "frame_numbers": frame_numbers
        }


class DynamicUIHelper:
    """Helper for creating dynamic UI widgets in ComfyUI nodes"""
    
    @staticmethod
    def create_sequence_widgets(default_start: int = 1, default_end: int = 100, default_step: int = 1) -> Dict:
        """Create standard sequence control widgets"""
        return {
            "sequence": [
                ["start_frame", "INT", {"default": default_start, "min": 0, "max": 999999}],
                ["end_frame", "INT", {"default": default_end, "min": 1, "max": 999999}],
                ["frame_step", "INT", {"default": default_step, "min": 1, "max": 100}]
            ]
        }
    
    @staticmethod
    def create_versioning_widgets() -> Dict:
        """Create versioning control widgets"""
        return {
            "versioning": [
                ["version", "INT", {"default": 1, "min": -1, "max": 999}]
            ]
        }
    
    @staticmethod
    def create_save_mode_widgets() -> Dict:
        """Create save mode control widgets for saver"""
        return {
            "sequence": [
                ["start_frame", "INT", {"default": 1, "min": 0, "max": 999999}],
                ["frame_step", "INT", {"default": 1, "min": 1, "max": 100}]
            ]
        }