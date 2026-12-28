"""Check the native profiling reader without a device."""
import json

import pytest

from tools.summarize_profile import PREFIX, summarize


def trace():
    command = dict(type="phase", phase="search", clock="opencl_device", units="ns", status="ok", ligand=0,
                   timestamps=[2, 4, 6, 11], duration=5)
    rows = [dict(type="header", inputs=2, lanes=8000), dict(type="device", programs="source"),
            dict(type="phase", phase="parse", clock="host_steady", units="ns", status="ok", duration=8, ligand=-1),
            command, dict(command, ligand=1),
            dict(type="completion", status="complete", row_count=5, elapsed_ns=100, parsed=2)]
    return [dict(row, schema_version=1, sequence=i) for i, row in enumerate(rows)]


def read(rows):
    return summarize(["other diagnostics\n", *(PREFIX + json.dumps(row) + "\n" for row in rows)])


def test_separate_clocks_and_missing_samples():
    rows = trace()
    result = read(rows)
    assert result["host_steady"]["parse"]["total_ns"] == 8
    assert result["opencl_device"]["search"] == {"counts": {"ok": 2}, "total_ns": 10}
    for status in ("unavailable", "invalid", "command_failed"):
        rows[3].update(status=status, timestamps=None, duration=None)
        stats = read(rows)["opencl_device"]["search"]
        assert stats == {"counts": {status: 1, "ok": 1}, "total_ns": None}


def test_incomplete_or_reordered_streams():
    rows = trace()
    for broken in ([], rows[:-1], rows[1:], rows[:2] + rows[3:], rows[:2] + rows[1:], rows + rows,
                   rows[:2] + rows[2:4][::-1] + rows[4:]):
        with pytest.raises(ValueError):
            read(broken)
    with pytest.raises(ValueError):
        summarize([PREFIX + "{"])


@pytest.mark.parametrize("index,change", [
    (0, {"schema_version": 2}), (0, {"sequence": False}), (1, {"programs": "unknown"}),
    (2, {"duration": -1}), (2, {"clock": "device"}), (3, {"duration": 8}),
    (3, {"timestamps": [1, 0, 6, 11]}), (3, {"timestamps": [6, 11]}), (3, {"ligand": 2}),
    (3, {"status": "unavailable", "duration": 0}), (4, {"units": "us"}),
    (5, {"row_count": 4}), (5, {"row_count": 5.0}), (5, {"parsed": 3}), (5, {"status": "aborted"}),
])
def test_bad_records(index, change):
    rows = trace()
    rows[index].update(change)
    with pytest.raises(ValueError):
        read(rows)
