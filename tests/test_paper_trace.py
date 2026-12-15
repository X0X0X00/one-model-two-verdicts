"""scripts/paper_trace.py: verbatim lines are wrapped to the text width without losing or reordering words."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_trace as pt  # noqa: E402


def test_long_line_wrapped_short_lines_kept():
    long = "Let's try to find an arithmetic expression using the numbers **2, 46, 82, 23** exactly once, " * 3
    text = "Try:\n" + long.strip() + "\n  indented short line\n<answer>(82 - 46)</answer>"
    out = pt.abridge(text).splitlines()
    assert out[0] == "Try:" and out[-1] == "<answer>(82 - 46)</answer>" and "  indented short line" in out
    assert all(len(l) <= pt.WIDTH for l in out)
    wrapped = out[1:out.index("  indented short line")]
    assert len(wrapped) > 1 and all(l.startswith("  ") for l in wrapped[1:])
    assert " ".join(l.strip() for l in wrapped).split() == long.split()


def test_abridge_counts_source_lines_before_wrapping():
    lines = [f"line {i} " + "x" * (120 if i == 0 else 3) for i in range(30)]
    out = pt.abridge("\n".join(lines), head=14, tail=5).splitlines()
    assert "[...]" in out and out[-1] == lines[-1]
    assert out.index("[...]") == 15  # 14 source lines, the first wrapped into two
