"""Direct tests for the apply_patch parser and the Python apply fallback."""

from __future__ import annotations

import pytest

from kinetic_sdk.files.patch import ApplyPatchTool, PatchApplyError, _FilePatch, _Hunk


@pytest.fixture(autouse=True)
def _force_python_fallback(monkeypatch):
    # These tests target the pure-Python parse/apply paths. When the Rust
    # extension is built it takes over via the same _patch_rs guard, so pin it
    # to None to exercise the source-tree fallback the audit left untested.
    monkeypatch.setattr("kinetic_sdk.files.patch._patch_rs", None)


def _parse(patch: str) -> list[_FilePatch]:
    return ApplyPatchTool._parse_patch(patch)


def _apply(original: str, file_patch: _FilePatch) -> str:
    return ApplyPatchTool._apply_file_patch(original, file_patch)


# --- parse --------------------------------------------------------------------

def test_parse_single_file_single_hunk():
    patch = (
        "--- a/foo.txt\n+++ b/foo.txt\n"
        "@@ -1,3 +1,3 @@\n"
        " line1\n- line2 old\n+ line2 new\n line3\n"
    )
    (fp,) = _parse(patch)
    assert fp.path == "foo.txt"
    assert len(fp.hunks) == 1
    h = fp.hunks[0]
    assert (h.old_start, h.old_count, h.new_start, h.new_count) == (1, 3, 1, 3)
    assert h.lines == (" line1\n", "- line2 old\n", "+ line2 new\n", " line3\n")


def test_parse_multiple_files_and_hunks_in_order():
    patch = (
        "diff --git a/a.txt b/a.txt\nindex 111..222 100644\n"
        "--- a/a.txt\n+++ b/a.txt\n@@ -1,1 +1,1 @@\n-a\n+b\n"
        "--- a/b.txt\n+++ b/b.txt\n"
        "@@ -1,2 +1,2 @@\n x\n-y\n+z\n"
        "@@ -5,1 +5,1 @@\n-r\n+s\n"
    )
    fps = _parse(patch)
    assert [fp.path for fp in fps] == ["a.txt", "b.txt"]
    assert len(fps[1].hunks) == 2  # two hunks for b.txt, preserved in order


def test_parse_raw_diff_metadata_lines_are_skipped():
    patch = (
        "diff --git a/x b/x\nnew file mode 100644\nindex 000..111\n"
        "--- a/x\n+++ b/x\n@@ -0,0 +1,1 @@\n+a\n"
    )
    (fp,) = _parse(patch)
    assert fp.path == "x"
    assert fp.hunks[0].lines == ("+a\n",)


def test_parse_rejects_empty_and_missing_content():
    with pytest.raises(PatchApplyError, match="no patch content"):
        _parse("   \n")
    with pytest.raises(PatchApplyError, match="expected --- file header"):
        _parse("some random text\n")


def test_parse_missing_plus_header_and_rename_rejected():
    with pytest.raises(PatchApplyError, match="missing \\+\\+\\+ file header"):
        _parse("--- a/x\n")
    with pytest.raises(PatchApplyError, match="renames are not supported"):
        _parse("--- a/old\n+++ b/new\n@@ -1,1 +1,1 @@\n x\n-x\n+x\n")


def test_parse_bad_hunk_header():
    with pytest.raises(PatchApplyError, match="expected @@ hunk header"):
        _parse("--- a/x\n+++ b/x\n@@ garbage\n")


def test_parse_no_hunks_for_known_file():
    with pytest.raises(PatchApplyError, match="no hunks for x"):
        _parse("--- a/x\n+++ b/x\n")


def test_parse_newline_marker_without_preceding_hunk_line():
    with pytest.raises(PatchApplyError, match="newline marker has no preceding hunk line"):
        _parse("--- a/x\n+++ b/x\n@@ -1,1 +1,1 @@\n\\ No newline at end of file\n")


def test_parse_newline_marker_strips_trailing_newline():
    patch = "--- a/x\n+++ b/x\n@@ -1,1 +1,0 @@\n-noeol\n\\ No newline at end of file\n"
    (fp,) = _parse(patch)
    assert fp.hunks[0].lines == ("-noeol",)  # joined + newline removed


def test_parse_hunk_count_mismatch_rejected():
    patch = "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n one\n-two\n"  # new_count 2 but only 1 new-seen
    with pytest.raises(PatchApplyError, match="hunk line counts do not match its header"):
        _parse(patch)


def test_parse_path_strips_a_b_prefixes_and_rejects_dev_null():
    assert ApplyPatchTool._parse_path("--- a/src/foo.py", "--- ") == "src/foo.py"
    assert ApplyPatchTool._parse_path("+++ b/foo.py", "+++ ") == "foo.py"
    with pytest.raises(PatchApplyError, match="must modify existing workspace files"):
        ApplyPatchTool._parse_path("--- /dev/null", "--- ")


# --- apply (Python fallback) --------------------------------------------------

def _mk(path, old_start, old_count, new_start, new_count, lines):
    return _FilePatch(path, (_Hunk(old_start, old_count, new_start, new_count, tuple(lines)),))


def test_apply_exact_match():
    orig = "one\ntwo\nthree\n"
    fp = _mk("x", 2, 1, 2, 1, ["-two\n", "+two!\n"])
    assert _apply(orig, fp) == "one\ntwo!\nthree\n"


def test_apply_preserves_crlf():
    orig = "one\r\ntwo\r\nthree\r\n"
    fp = _mk("x", 2, 1, 2, 1, ["-two\r\n", "+two!\r\n"])
    assert _apply(orig, fp) == "one\r\ntwo!\r\nthree\r\n"


def test_apply_hunk_position_outside_file():
    fp = _mk("x", 99, 1, 99, 1, ["-a\n", "+b\n"])
    with pytest.raises(PatchApplyError, match="outside the file"):
        _apply("a\n", fp)


def test_apply_zero_count_insertion():
    orig = "one\ntwo\n"
    fp = _mk("x", 2, 0, 3, 1, ["+three\n"])
    assert _apply(orig, fp) == "one\ntwo\nthree\n"


def test_apply_fuzzy_unique_nearby_context():
    # stated line 6 (= idx5) is 'f', but that context really lives at idx1
    orig = "a\nb\nc\nd\ne\nf\ng\nh\n"
    fp = _mk("x", 6, 1, 6, 1, ["-f\n", "+F\n"])
    assert _apply(orig, fp) == "a\nb\nc\nd\ne\nF\ng\nh\n"


def test_apply_rejects_unmatched_context_within_20_lines():
    orig = "q\n" * 50
    fp = _mk("x", 1, 1, 1, 1, ["-zzz\n", "+aaa\n"])
    with pytest.raises(PatchApplyError, match="does not match the file within 20 lines"):
        _apply(orig, fp)
