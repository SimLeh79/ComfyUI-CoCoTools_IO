"""
Path separator and frame pattern matrix for the CoCo Tools IO nodes.

Standalone: no pytest, no new dependency. Run it with the ComfyUI venv, which
is where OpenImageIO, torch and PIL live:

    C:\\COMFY\\ITL_260811\\ComfyUI\\.venv\\Scripts\\python.exe tests/test_path_and_pattern_matrix.py

Every case carries the tag of the commit that is supposed to make it pass:

    [a] path separators
    [b] frame patterns, single run, numeric ordering
    [c] Saver output naming, versioning, tooltips
    [d] one preview per sequence instead of one per frame
    [e] one progress update per frame loaded and per file written
    [f] the Auto frame range scan behind the button

The matrix always prints every case, but only cases up to --upto count towards
the exit code. Without that, the "before" runs of (a) and (b) would drown a real
regression under the expected failures of the later stages.

    python tests/test_path_and_pattern_matrix.py --upto a
"""

import argparse
import contextlib
import importlib
import importlib.util
import json
import logging
import os
import shutil
import sys
import tempfile
import traceback
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = "cocotools_io_under_test"
TAG_ORDER = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6}

FIXTURE_EXR = os.path.join(ROOT, "img", "cocotools_rhino.exr")


# --------------------------------------------------------------------------
# Harness
# --------------------------------------------------------------------------

CASES = []


def case(tag, name):
    """Register a check under the commit tag that should make it pass."""
    def deco(fn):
        CASES.append((tag, name, fn))
        return fn
    return deco


class LogCapture:
    """Collect records emitted by the sequence utilities."""

    def __init__(self):
        self.records = []

    def __enter__(self):
        self.handler = logging.Handler()
        self.handler.emit = self.records.append
        logging.getLogger().addHandler(self.handler)
        self._prev_level = logging.getLogger().level
        logging.getLogger().setLevel(logging.DEBUG)
        return self

    def __exit__(self, *exc):
        logging.getLogger().removeHandler(self.handler)
        logging.getLogger().setLevel(self._prev_level)
        return False

    def messages(self, min_level=logging.WARNING):
        return [
            r.getMessage()
            for r in self.records
            if r.levelno >= min_level and "sequence_utils" in r.name
        ]

    def levels(self):
        return {
            r.levelno
            for r in self.records
            if "sequence_utils" in r.name
        }


def expect_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return True
    except Exception as e:
        raise AssertionError(
            f"expected {exc_type.__name__}, got {type(e).__name__}: {e}"
        )
    raise AssertionError(f"expected {exc_type.__name__}, nothing was raised")


def names_in(directory):
    return sorted(os.listdir(directory))


# --------------------------------------------------------------------------
# Package import (folder_paths is a ComfyUI root module, absent from the venv)
# --------------------------------------------------------------------------

TMP = tempfile.mkdtemp(prefix="cocotools_io_test_")
OUT_DIR = os.path.join(TMP, "comfy_output")
TEMP_DIR = os.path.join(TMP, "comfy_temp")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

_folder_paths = types.ModuleType("folder_paths")
_folder_paths.get_output_directory = lambda: OUT_DIR
_folder_paths.get_temp_directory = lambda: TEMP_DIR
_folder_paths.get_input_directory = lambda: TMP
sys.modules["folder_paths"] = _folder_paths


def load_package():
    spec = importlib.util.spec_from_file_location(
        PKG,
        os.path.join(ROOT, "__init__.py"),
        submodule_search_locations=[ROOT],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[PKG] = module
    spec.loader.exec_module(module)
    return module


PACK = load_package()

# The package configures root logging on import. Silence the console so the
# matrix stays readable; LogCapture still sees the records it needs.
logging.getLogger().handlers[:] = [logging.NullHandler()]
logging.getLogger().setLevel(logging.WARNING)

sequence_utils = importlib.import_module(PKG + ".utils.sequence_utils")
SequenceHandler = sequence_utils.SequenceHandler
SaverNode = PACK.NODE_CLASS_MAPPINGS["SaverNode"]
LoadExrSequence = PACK.NODE_CLASS_MAPPINGS["LoadExrSequence"]
LoadExr = PACK.NODE_CLASS_MAPPINGS["LoadExr"]
ImageLoader = PACK.NODE_CLASS_MAPPINGS["ImageLoader"]

import torch  # noqa: E402  (after the package, so torch is already warm)
from PIL import Image  # noqa: E402


def path_utils():
    """utils.path_utils only exists from commit (a) onwards."""
    try:
        return importlib.import_module(PKG + ".utils.path_utils")
    except ImportError as e:
        raise AssertionError(f"utils/path_utils.py is missing: {e}")


def scan_frame_range():
    """utils.frame_range only exists from commit (f) onwards."""
    try:
        return importlib.import_module(PKG + ".utils.frame_range").scan_frame_range
    except ImportError as e:
        raise AssertionError(f"utils/frame_range.py is missing: {e}")


def scan(folder, name):
    """Scan a fixture folder the way the route does."""
    return scan_frame_range()(os.path.join(DIRS[folder], name))


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------

DIRS = {}


def build_fixtures():
    layout = {
        "base": ["seq_0001.exr", "seq_0002.exr", "seq_0003.exr"],
        "dots": [
            "seqTruc01_AB-02.0001.exr",
            "seqTruc01_AB-02.0002.exr",
            "seqTruc01_AB-02.0003.exr",
            "seqTrucA_02_01.002.exr",
            "seqTrucA_02_01.003.exr",
            "seqTrucA_02_01.004.exr",
            "sq01.01.exr",
            "sq01.02.exr",
        ],
        # 9999 must come back before 12345: lexicographic ordering inverts them.
        "overflow": ["seq_9999.exr", "seq_12345.exr"],
        # 012345 carries a non significant zero beyond the pattern width.
        "edge": ["seq_0001.exr", "seq_12345.exr", "seq_012345.exr"],
        # Frame 2 is missing: the loader fills the hole with a white frame.
        "gap": ["seq_0001.exr", "seq_0003.exr"],
        # Three frames on 2s: a regular step, not two holes.
        "ontwos": ["seq_0001.exr", "seq_0003.exr", "seq_0005.exr"],
        "PROJ2024": ["seq_0001.exr"],
        "brack[1]": ["seq_0001.exr", "seq_0002.exr"],
        "single": ["truc_01.002.exr"],
    }
    for folder, files in layout.items():
        target = os.path.join(TMP, folder)
        os.makedirs(target, exist_ok=True)
        DIRS[folder] = target
        for name in files:
            shutil.copyfile(FIXTURE_EXR, os.path.join(target, name))

    # Non EXR fixtures for the two exact-name loaders.
    img = Image.new("RGB", (8, 8), (30, 60, 90))
    img.save(os.path.join(DIRS["single"], "machin.tiff"))
    img.save(os.path.join(DIRS["single"], "shot#1.png"))

    DIRS["write"] = os.path.join(TMP, "write")
    os.makedirs(DIRS["write"], exist_ok=True)


def fwd(path):
    """Same path, forward slashes."""
    return path.replace(os.sep, "/")


def fresh_write_dir(name):
    target = os.path.join(DIRS["write"], name)
    if os.path.isdir(target):
        shutil.rmtree(target)
    os.makedirs(target, exist_ok=True)
    return target


def save(images=None, **kwargs):
    """Call SaverNode.save_images with the defaults this suite cares about."""
    node = SaverNode()
    if images is None:
        images = torch.rand(1, 8, 8, 3)
    params = dict(
        images=images,
        save_mode="single",
        file_type="exr",
        use_versioning=False,
    )
    params.update(kwargs)
    return node.save_images(**params)


# --------------------------------------------------------------------------
# [a] Separators
# --------------------------------------------------------------------------

@case("a", "find_sequence_files: backslash + #### (reference)")
def _():
    pattern = os.path.join(DIRS["base"], "seq_####.exr")
    found = SequenceHandler.find_sequence_files(pattern)
    assert len(found) == 3, f"expected 3 files, got {len(found)}: {found}"


@case("a", "find_sequence_files: forward slash + #### (the reported bug)")
def _():
    pattern = fwd(os.path.join(DIRS["base"], "seq_####.exr"))
    found = SequenceHandler.find_sequence_files(pattern)
    assert len(found) == 3, f"expected 3 files, got {len(found)}: {found}"


@case("a", "find_sequence_files: both separators return the same set")
def _():
    back = SequenceHandler.find_sequence_files(
        os.path.join(DIRS["base"], "seq_####.exr"))
    forward = SequenceHandler.find_sequence_files(
        fwd(os.path.join(DIRS["base"], "seq_####.exr")))
    norm = lambda paths: sorted(os.path.basename(p) for p in paths)
    assert norm(back) == norm(forward), f"{norm(back)} != {norm(forward)}"


@case("a", "LoadExrSequence.IS_CHANGED: same key for / and \\, not NaN")
def _():
    back = os.path.join(DIRS["base"], "seq_####.exr")
    key_b = LoadExrSequence.IS_CHANGED(back, 1, 3, 1, False)
    key_f = LoadExrSequence.IS_CHANGED(fwd(back), 1, 3, 1, False)
    assert key_b == key_f, f"keys differ:\n  {key_b}\n  {key_f}"
    assert key_b == key_b, "key is NaN (float NaN never equals itself)"


@case("a", "LoadExr: exact name with dots, forward slash")
def _():
    target = fwd(os.path.join(DIRS["single"], "truc_01.002.exr"))
    result = LoadExr().load_image(target)
    assert result is not None and len(result) >= 1


@case("a", "ImageLoader: machin.tiff, forward slash")
def _():
    target = fwd(os.path.join(DIRS["single"], "machin.tiff"))
    result = ImageLoader().load_regular_image(target)
    assert result is not None and len(result) >= 1


@case("a", "Saver: forward slash file_path writes to the right folder")
def _():
    target = fresh_write_dir("sep_fwd")
    save(file_path=fwd(target), filename="out", file_type="exr")
    assert names_in(target) == ["out.exr"], names_in(target)


@case("a", "normalize_separators: POSIX keeps backslashes intact")
def _():
    mod = path_utils()
    saved = os.altsep
    try:
        os.altsep = None
        assert mod.normalize_separators(r"a\b\c.exr") == r"a\b\c.exr"
    finally:
        os.altsep = saved


# --------------------------------------------------------------------------
# [b] Frame patterns
# --------------------------------------------------------------------------

@case("b", "normalize_frame_pattern: %04d -> ####")
def _():
    mod = path_utils()
    assert mod.normalize_frame_pattern("seq_%04d.exr") == "seq_####.exr"
    assert mod.normalize_frame_pattern("seq_%02d.exr") == "seq_##.exr"


@case("b", "normalize_frame_pattern: bare %d and %1d are refused")
def _():
    mod = path_utils()
    expect_raises(ValueError, mod.normalize_frame_pattern, "seq_%d.exr")
    expect_raises(ValueError, mod.normalize_frame_pattern, "seq_%1d.exr")
    expect_raises(ValueError, mod.normalize_frame_pattern, "seq_%01d.exr")


@case("b", "normalize_frame_pattern: % in a folder name is left alone")
def _():
    mod = path_utils()
    weird = os.path.join("C:" + os.sep, "100%_backup", "seq_%04d.exr")
    out = mod.normalize_frame_pattern(weird)
    assert out.endswith("seq_####.exr"), out
    assert "100%_backup" in out, out


@case("b", "parse_frame_pattern: one run, none, and the multi-run refusal")
def _():
    parse = getattr(SequenceHandler, "parse_frame_pattern", None)
    assert parse is not None, "SequenceHandler.parse_frame_pattern is missing"
    prefix, width, suffix = parse("seq_####.exr")
    assert (prefix, width, suffix) == ("seq_", 4, ".exr"), (prefix, width, suffix)
    assert parse("plain.exr") is None
    assert parse("shot#1.png") is None, "a lone # is a literal, not a pattern"
    expect_raises(ValueError, parse, "shot_##_take_####.exr")


@case("b", "read: %04d finds the same files as ####")
def _():
    a = SequenceHandler.find_sequence_files(
        os.path.join(DIRS["base"], "seq_####.exr"))
    b = SequenceHandler.find_sequence_files(
        os.path.join(DIRS["base"], "seq_%04d.exr"))
    assert len(b) == 3, f"expected 3, got {len(b)}"
    assert sorted(a) == sorted(b)


@case("b", "read: dot-style names give the right frame numbers")
def _():
    find = getattr(SequenceHandler, "find_sequence_frames", None)
    assert find is not None, "SequenceHandler.find_sequence_frames is missing"
    expectations = [
        ("seqTruc01_AB-02.####.exr", [1, 2, 3]),
        ("seqTrucA_02_01.%03d.exr", [2, 3, 4]),
        ("sq01.##.exr", [1, 2]),
    ]
    for name, expected in expectations:
        frames = find(os.path.join(DIRS["dots"], name))
        got = [n for n, _ in frames]
        assert got == expected, f"{name}: expected {expected}, got {got}"


@case("b", "read: forward slash works on dot-style names too")
def _():
    find = getattr(SequenceHandler, "find_sequence_frames", None)
    assert find is not None, "SequenceHandler.find_sequence_frames is missing"
    pattern = fwd(os.path.join(DIRS["dots"], "seqTruc01_AB-02.%04d.exr"))
    got = [n for n, _ in find(pattern)]
    assert got == [1, 2, 3], got


@case("b", "read: padding is a minimum, 12345 is found under ####")
def _():
    find = getattr(SequenceHandler, "find_sequence_frames", None)
    assert find is not None, "SequenceHandler.find_sequence_frames is missing"
    frames = find(os.path.join(DIRS["overflow"], "seq_####.exr"))
    assert [n for n, _ in frames] == [9999, 12345], frames


@case("b", "read: ordering is numeric, 9999 before 12345")
def _():
    found = SequenceHandler.find_sequence_files(
        os.path.join(DIRS["overflow"], "seq_####.exr"))
    got = [os.path.basename(p) for p in found]
    assert got == ["seq_9999.exr", "seq_12345.exr"], (
        f"lexicographic ordering leaked through: {got}")


@case("b", "read: a non significant zero beyond the width is rejected")
def _():
    find = getattr(SequenceHandler, "find_sequence_frames", None)
    assert find is not None, "SequenceHandler.find_sequence_frames is missing"
    frames = find(os.path.join(DIRS["edge"], "seq_####.exr"))
    got = sorted(n for n, _ in frames)
    assert got == [1, 12345], f"expected [1, 12345], got {got}"
    kept = [os.path.basename(p) for _, p in frames]
    assert "seq_012345.exr" not in kept, kept


@case("b", "read: a partial rejection is reported, not swallowed")
def _():
    with LogCapture() as log:
        SequenceHandler.find_sequence_files(
            os.path.join(DIRS["edge"], "seq_####.exr"))
    warnings = log.messages(logging.WARNING)
    assert warnings, "a partially rejected glob must warn"
    joined = " ".join(warnings)
    assert "1" in joined and "2" in joined, (
        f"the warning must carry the accepted/rejected counts: {warnings}")


@case("b", "read: a wholly rejected glob logs at error level")
def _():
    # Width 2 against 4-digit files: the glob prefilter still returns them
    # (they do start with two digits) and the regex then throws them all out.
    with LogCapture() as log:
        found = SequenceHandler.find_sequence_files(
            os.path.join(DIRS["base"], "seq_##.exr"))
    assert found == [], f"0001 is not a two-digit frame, got {found}"
    assert logging.ERROR in log.levels(), (
        f"expected an error level record, saw {sorted(log.levels())}")


@case("b", "read: a pattern wider than the files matches nothing, with a warning")
def _():
    with LogCapture() as log:
        found = SequenceHandler.find_sequence_files(
            os.path.join(DIRS["base"], "seq_#####.exr"))
    assert found == [], f"a wider pattern must match nothing, got {found}"
    assert log.messages(logging.WARNING), "an empty result must be announced"


@case("b", "read: a lone # stays a literal character")
def _():
    target = os.path.join(DIRS["single"], "shot#1.png")
    result = ImageLoader().load_regular_image(target)
    assert result is not None and len(result) >= 1


@case("b", "load_sequence: real batch through OpenImageIO")
def _():
    node = LoadExrSequence()
    result = node.load_sequence(
        os.path.join(DIRS["base"], "seq_%04d.exr"), 1, 3, 1, False)
    data = result["result"] if isinstance(result, dict) else result
    assert data[0].shape[0] == 3, f"expected a batch of 3, got {data[0].shape}"


@case("b", "load_sequence raises on a refused pattern, IS_CHANGED does not")
def _():
    node = LoadExrSequence()
    for bad in ("seq_%d.exr", "shot_##_take_####.exr"):
        pattern = os.path.join(DIRS["base"], bad)
        key = LoadExrSequence.IS_CHANGED(pattern, 1, 3, 1, False)
        assert key != key, (
            f"IS_CHANGED must return NaN for {bad}, got {key!r}")
        expect_raises(ValueError, node.load_sequence, pattern, 1, 3, 1, False)


@case("b", "read: a folder containing [ ] still globs")
def _():
    found = SequenceHandler.find_sequence_files(
        os.path.join(DIRS["brack[1]"], "seq_####.exr"))
    assert len(found) == 2, f"expected 2 files, got {len(found)}: {found}"


# --------------------------------------------------------------------------
# [c] Saver output naming
# --------------------------------------------------------------------------

@case("c", "saver: file_type always wins over the typed extension")
def _():
    expectations = [
        ("file.png", "png", "file.png"),
        ("file", "png", "file.png"),
        ("file.png", "exr", "file.exr"),
        ("truc_01.002", "exr", "truc_01.002.exr"),
    ]
    for filename, file_type, expected in expectations:
        target = fresh_write_dir("ext_" + expected.replace(".", "_"))
        save(file_path=target, filename=filename, file_type=file_type)
        assert names_in(target) == [expected], (
            f"{filename!r} + {file_type} -> {names_in(target)}, "
            f"expected [{expected!r}]")


@case("c", "saver: start_frame is a real widget")
def _():
    required = SaverNode.INPUT_TYPES()["required"]
    assert "start_frame" in required, sorted(required)


@case("c", "saver: use_versioning and start_frame carry tooltips")
def _():
    required = SaverNode.INPUT_TYPES()["required"]
    for key in ("use_versioning", "start_frame"):
        assert key in required, f"{key} is missing from INPUT_TYPES"
        options = required[key][1]
        assert options.get("tooltip"), f"{key} has no tooltip"


@case("c", "saver: sequence naming across pattern widths")
def _():
    expectations = [
        ("bidule.####", "exr", ["bidule.0001.exr", "bidule.0002.exr"]),
        ("bidule.%02d", "exr", ["bidule.01.exr", "bidule.02.exr"]),
        ("seqTruc01_AB-02.###", "exr",
         ["seqTruc01_AB-02.001.exr", "seqTruc01_AB-02.002.exr"]),
    ]
    for filename, file_type, expected in expectations:
        target = fresh_write_dir("seq_" + filename.replace(".", "_").replace("%", "p"))
        save(images=torch.rand(2, 8, 8, 3), file_path=target,
             filename=filename, file_type=file_type,
             save_mode="sequence", start_frame=1)
        got = names_in(target)
        assert got == sorted(expected), f"{filename}: {got} != {sorted(expected)}"
        assert not any("#" in n or "%" in n for n in got), got


@case("c", "saver: sequence mode without a pattern is an explicit error")
def _():
    target = fresh_write_dir("seq_nopattern")
    expect_raises(
        ValueError, save,
        images=torch.rand(2, 8, 8, 3), file_path=target,
        filename="nopattern", file_type="exr", save_mode="sequence")


@case("c", "saver: refused patterns raise on the write side too")
def _():
    target = fresh_write_dir("seq_refused")
    for bad in ("shot_##_take_####", "bidule.%d"):
        expect_raises(
            ValueError, save,
            images=torch.rand(2, 8, 8, 3), file_path=target,
            filename=bad, file_type="exr", save_mode="sequence")


@case("c", "saver: start_frame drives the first written frame")
def _():
    target = fresh_write_dir("startframe")
    save(images=torch.rand(3, 8, 8, 3), file_path=target,
         filename="bidule.####", file_type="exr",
         save_mode="sequence", start_frame=1001)
    assert names_in(target) == [
        "bidule.1001.exr", "bidule.1002.exr", "bidule.1003.exr"
    ], names_in(target)


@case("c", "saver: writing past the padding width does not truncate")
def _():
    target = fresh_write_dir("overflow_write")
    save(images=torch.rand(3, 8, 8, 3), file_path=target,
         filename="bidule.####", file_type="exr",
         save_mode="sequence", start_frame=9998)
    assert names_in(target) == [
        "bidule.10000.exr", "bidule.9998.exr", "bidule.9999.exr"
    ], names_in(target)


@case("c", "saver: versioning off overwrites")
def _():
    target = fresh_write_dir("version_off")
    for _ in range(2):
        save(file_path=target, filename="truc", file_type="png",
             use_versioning=False)
    assert names_in(target) == ["truc.png"], names_in(target)


@case("c", "saver: versioning on takes the first free _N")
def _():
    target = fresh_write_dir("version_on")
    for _ in range(3):
        save(file_path=target, filename="truc", file_type="png",
             use_versioning=True)
    assert names_in(target) == ["truc.png", "truc_1.png", "truc_2.png"], \
        names_in(target)


@case("c", "saver: _N sits before the frame number and holds for the sequence")
def _():
    target = fresh_write_dir("version_seq")
    for _ in range(2):
        save(images=torch.rand(2, 8, 8, 3), file_path=target,
             filename="bidule.####", file_type="exr",
             save_mode="sequence", start_frame=1, use_versioning=True)
    assert names_in(target) == [
        "bidule.0001.exr", "bidule.0002.exr",
        "bidule_1.0001.exr", "bidule_1.0002.exr",
    ], names_in(target)


@case("c", "saver: versioning reuses the first freed slot")
def _():
    target = fresh_write_dir("version_hole")
    for _ in range(3):
        save(file_path=target, filename="truc", file_type="png",
             use_versioning=True)
    os.remove(os.path.join(target, "truc_1.png"))
    save(file_path=target, filename="truc", file_type="png",
         use_versioning=True)
    assert names_in(target) == ["truc.png", "truc_1.png", "truc_2.png"], \
        names_in(target)


@case("c", "saver: a digit-bearing folder name is left alone")
def _():
    target = os.path.join(fresh_write_dir("digits"), "PROJ2024")
    os.makedirs(target, exist_ok=True)
    save(images=torch.rand(2, 8, 8, 3), file_path=target,
         filename="bidule.####", file_type="exr",
         save_mode="sequence", start_frame=1)
    assert os.path.isdir(target), "the folder name was rewritten"
    assert names_in(target) == ["bidule.0001.exr", "bidule.0002.exr"], \
        names_in(target)


@case("c", "saver: a folder containing [ ] accepts writes")
def _():
    target = os.path.join(fresh_write_dir("brackets"), "shot[1]")
    os.makedirs(target, exist_ok=True)
    save(file_path=target, filename="truc", file_type="png")
    assert names_in(target) == ["truc.png"], names_in(target)


# --------------------------------------------------------------------------
# (d) One preview per sequence, and a batch that does not move
# --------------------------------------------------------------------------

def previews_in_temp():
    return sorted(f for f in os.listdir(TEMP_DIR) if f.startswith("coco_preview_"))


@case("d", "load_sequence: return structure is the ComfyUI envelope")
def _():
    node = LoadExrSequence()
    result = node.load_sequence(
        os.path.join(DIRS["base"], "seq_%04d.exr"), 1, 3, 1, False)

    assert isinstance(result, dict), f"expected the ui envelope, got {type(result)}"
    assert sorted(result) == ["result", "ui"], sorted(result)
    assert result["ui"]["images"], "the sequence must still preview one frame"

    data = result["result"]
    assert len(data) == 7, f"expected 7 outputs, got {len(data)}"

    rgb, alpha = data[0], data[1]
    assert rgb.dtype is torch.float32, rgb.dtype
    assert alpha.dtype is torch.float32, alpha.dtype
    assert rgb.dim() == 4 and rgb.shape[0] == 3 and rgb.shape[3] == 3, rgb.shape
    assert alpha.dim() == 3 and alpha.shape[0] == 3, alpha.shape
    assert alpha.shape[1:] == rgb.shape[1:3], (alpha.shape, rgb.shape)

    assert isinstance(data[2], dict) and isinstance(data[3], dict), \
        "cryptomatte and layers must stay dictionaries"

    info = json.loads(data[6]).get("sequence_info")
    assert info and info["total_frames"] == 3, info


@case("d", "load_sequence: one preview for the whole batch, not one per frame")
def _():
    before = previews_in_temp()
    node = LoadExrSequence()
    node.load_sequence(os.path.join(DIRS["base"], "seq_%04d.exr"), 1, 3, 1, False)
    written = [f for f in previews_in_temp() if f not in before]

    assert len(written) == 1, (
        f"a 3 frame sequence wrote {len(written)} previews; every frame passing "
        f"through process_exr_data with its preview on costs about a third of "
        f"the load: {written}")


@case("d", "load_exr: the single image node still previews at full size")
def _():
    before = previews_in_temp()
    result = LoadExr().load_image(FIXTURE_EXR)
    written = [f for f in previews_in_temp() if f not in before]

    assert isinstance(result, dict) and result["ui"]["images"], \
        "Load EXR must keep returning a preview envelope"
    assert len(written) == 1, written

    with Image.open(os.path.join(TEMP_DIR, written[0])) as preview:
        size = preview.size
    assert size == (256, 144), \
        f"the single image preview must stay unresized, got {size}"


# --------------------------------------------------------------------------
# (e) One progress update per frame loaded and per file written
# --------------------------------------------------------------------------

def node_module(name):
    return importlib.import_module(PKG + ".modules." + name)


@contextlib.contextmanager
def recorded_progress(module):
    """Stand a counter in for ProgressBar and force the flag the module reads.

    Outside ComfyUI the flag is false and the bar is never built, so the module
    has to be pushed into the branch it would take under ComfyUI.
    """
    built = []

    class Recorder:
        def __init__(self, total, node_id=None):
            self.total = total
            self.updates = []
            built.append(self)

        def update(self, value):
            self.updates.append(value)

    previous = (module.ProgressBar, module.PROGRESS_BAR_ENABLED)
    module.ProgressBar = Recorder
    module.PROGRESS_BAR_ENABLED = True
    try:
        yield built
    finally:
        module.ProgressBar, module.PROGRESS_BAR_ENABLED = previous


@case("e", "load_sequence: one progress update per frame")
def _():
    module = node_module("load_exr_sequence")
    with recorded_progress(module) as built:
        LoadExrSequence().load_sequence(
            os.path.join(DIRS["base"], "seq_%04d.exr"), 1, 3, 1, False)

    assert len(built) == 1, f"expected one progress bar, got {len(built)}"
    assert built[0].total == 3, built[0].total
    assert built[0].updates == [1, 1, 1], (
        f"a 3 frame load reported {built[0].updates}; the loop leaves by three "
        f"paths -- first frame, missing frame, normal or rescued -- and each "
        f"must count its frame exactly once")


@case("e", "load_sequence: a missing frame still counts once")
def _():
    module = node_module("load_exr_sequence")
    with recorded_progress(module) as built:
        result = LoadExrSequence().load_sequence(
            os.path.join(DIRS["gap"], "seq_%04d.exr"), 1, 3, 1, False)

    # Without this case the placeholder branch is never taken: a complete
    # sequence exercises two of the three exits and leaves the third to rot.
    assert built[0].updates == [1, 1, 1], (
        f"frames 1 and 3 exist, frame 2 does not; the white placeholder still "
        f"costs a batch entry and must be counted: {built[0].updates}")
    assert result["result"][0].shape[0] == 3, result["result"][0].shape


@case("e", "save_images: one progress update per file written")
def _():
    module = node_module("saver")
    target = fresh_write_dir("progress_seq")
    with recorded_progress(module) as built:
        save(images=torch.rand(3, 8, 8, 3), file_path=target,
             filename="bidule.####", file_type="exr",
             save_mode="sequence", start_frame=1)

    assert len(built) == 1, f"expected one progress bar, got {len(built)}"
    assert built[0].total == 3, built[0].total
    assert built[0].updates == [1, 1, 1], built[0].updates
    assert len(names_in(target)) == 3, names_in(target)


@case("e", "progress: a single frame or image builds no bar at all")
def _():
    module = node_module("saver")
    target = fresh_write_dir("progress_single")
    with recorded_progress(module) as built:
        save(images=torch.rand(1, 8, 8, 3), file_path=target,
             filename="bidule", file_type="exr")

    assert built == [], f"a batch of one must not build a bar, got {len(built)}"


@case("e", "progress: outside ComfyUI the fallback is a no-op")
def _():
    assert "comfy" not in sys.modules, \
        "this check only means anything when ComfyUI is absent"
    for name in ("load_exr_sequence", "saver"):
        module = node_module(name)
        assert module.PROGRESS_BAR_ENABLED is False, name
        assert module.ProgressBar is None, (
            f"{name}: the fallback must leave ProgressBar None, which is what "
            f"every call site is guarded against")


# --------------------------------------------------------------------------
# (f) The Auto frame range scan behind the button
# --------------------------------------------------------------------------

@case("f", "scan: a complete sequence reports its range and no gap")
def _():
    result = scan("base", "seq_####.exr")
    assert result["ok"], result
    assert (result["count"], result["first"], result["last"]) == (3, 1, 3), result
    assert result["gaps"] == [], result["gaps"]
    assert result["missing_count"] == 0, result


@case("f", "scan: a hole is an interval, and the range still spans it")
def _():
    result = scan("gap", "seq_####.exr")
    assert result["ok"], result
    assert (result["count"], result["first"], result["last"]) == (2, 1, 3), result
    assert result["gaps"] == [[2, 2]], result["gaps"]
    assert result["missing_count"] == 1, result
    # min/max, never the longest run: the button reports the plate it found and
    # lets load_sequence fill the hole with the white frame it already makes.


@case("f", "scan: a wide hole stays one interval, not 2345 numbers")
def _():
    result = scan("overflow", "seq_####.exr")
    assert result["ok"], result
    assert (result["first"], result["last"]) == (9999, 12345), result
    assert result["gaps"] == [[10000, 12344]], (
        f"a gap must be reported as a range; got {len(result['gaps'])} entries")
    assert result["missing_count"] == 2345, result["missing_count"]
    assert result["step_hint"] is None, (
        "two frames always look regular; claiming a step of 2346 here would "
        "turn a hole into a tidy sequence")


@case("f", "scan: three frames on 2s are a regular step, not two holes")
def _():
    result = scan("ontwos", "seq_####.exr")
    assert result["ok"], result
    assert result["step_hint"] == 2, result
    assert result["gaps"] == [], result["gaps"]
    assert "regular step 2" in result["message"], result["message"]


@case("f", "scan: ####, %04d, / and \\ all give the same answer")
def _():
    spellings = [
        os.path.join(DIRS["base"], "seq_####.exr"),
        os.path.join(DIRS["base"], "seq_%04d.exr"),
        fwd(os.path.join(DIRS["base"], "seq_####.exr")),
        fwd(os.path.join(DIRS["base"], "seq_%04d.exr")),
    ]
    answers = [scan_frame_range()(s) for s in spellings]
    keys = ("ok", "count", "first", "last", "gaps")
    reference = {k: answers[0][k] for k in keys}
    for spelling, answer in zip(spellings, answers):
        assert {k: answer[k] for k in keys} == reference, (spelling, answer)


@case("f", "scan: the padding rejection of [b] shows through the scan")
def _():
    result = scan("edge", "seq_####.exr")
    assert result["ok"], result
    assert (result["count"], result["first"], result["last"]) == (2, 1, 12345), result


@case("f", "scan: refused patterns come back as a message, not an exception")
def _():
    for bad in ("seq_%d.exr", "seq_%01d.exr"):
        result = scan("base", bad)
        assert not result["ok"], (bad, result)
        assert "at least 2" in result["message"], (bad, result["message"])

    result = scan("base", "shot_##_take_####.exr")
    assert not result["ok"], result
    assert "Ambiguous" in result["message"], result["message"]


@case("f", "scan: a name with no pattern is refused, by name")
def _():
    result = scan("base", "seq_0001.exr")
    assert not result["ok"], result
    assert "No frame pattern" in result["message"], result["message"]
    assert "seq_0001.exr" in result["message"], result["message"]


@case("f", "scan: a missing folder is not an empty folder")
def _():
    result = scan_frame_range()(
        os.path.join(TMP, "no_such_folder", "seq_####.exr"))
    assert not result["ok"], result
    assert "Folder not found" in result["message"], result["message"]

    empty = fresh_write_dir("scan_empty")
    result = scan_frame_range()(os.path.join(empty, "seq_####.exr"))
    assert not result["ok"], result
    assert "No file matches" in result["message"], result["message"]


@case("f", "scan: never raises, whatever it is handed")
def _():
    # It answers an HTTP route: a traceback there is a 500 instead of a
    # sentence telling the user what to retype.
    hostile = [
        None, "", "   ", 12345, os.sep, DIRS["base"],
        os.path.join(DIRS["base"], "seq_%d.exr"),
        os.path.join(DIRS["base"], "shot_##_take_####.exr"),
        os.path.join(TMP, "no_such_folder", "seq_####.exr"),
    ]
    for value in hostile:
        result = scan_frame_range()(value)
        assert isinstance(result, dict), (value, result)
        assert "ok" in result and "message" in result, (value, result)
        assert isinstance(result["message"], str) and result["message"], (value, result)


@case("f", "server_routes imports without ComfyUI and registers nothing")
def _():
    assert "server" not in sys.modules, \
        "this check only means anything when ComfyUI is absent"
    module = importlib.import_module(PKG + ".server_routes")
    assert module.PromptServer is None, module.PromptServer
    assert module.web is None, module.web
    assert not hasattr(module, "cocotools_frame_range"), (
        "the route must not be defined when there is no server to hang it on; "
        "the guard has to cover the decorator, not only the import")
    assert module.scan_frame_range is scan_frame_range(), \
        "the route and the tests must exercise the same function"


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upto", choices=sorted(TAG_ORDER),
        default=max(TAG_ORDER, key=TAG_ORDER.get),
        help="highest commit tag that counts towards the exit code "
             "(default: the last one, so a new stage counts the day it lands)")
    args = parser.parse_args()
    ceiling = TAG_ORDER[args.upto]

    build_fixtures()

    width = max(len(name) for _, name, _ in CASES)
    counted_failures = 0
    later_failures = 0
    details = []

    print()
    print(f"  fixtures: {TMP}")
    print(f"  counting tags up to [{args.upto}]")
    print()

    for tag, name, fn in CASES:
        counts = TAG_ORDER[tag] <= ceiling
        try:
            fn()
            status = "PASS"
        except Exception as e:
            status = "FAIL"
            details.append((tag, name, e, traceback.format_exc()))
            if counts:
                counted_failures += 1
            else:
                later_failures += 1
        marker = " " if counts else "~"
        print(f"  [{tag}]{marker} {name.ljust(width)}  {status}")

    print()
    for tag, name, exc, tb in details:
        scope = "counted" if TAG_ORDER[tag] <= ceiling else "expected at this stage"
        print(f"  --- [{tag}] {name}  ({scope})")
        for line in str(exc).splitlines() or [""]:
            print(f"      {line}")
        if os.environ.get("COCOTOOLS_TEST_TRACEBACK"):
            print(tb)
        print()

    total = len(CASES)
    counted = sum(1 for t, _, _ in CASES if TAG_ORDER[t] <= ceiling)
    print(f"  {counted - counted_failures}/{counted} counted checks pass "
          f"({total} total, {later_failures} failing in later stages)")
    print()

    shutil.rmtree(TMP, ignore_errors=True)
    return 1 if counted_failures else 0


if __name__ == "__main__":
    sys.exit(main())
