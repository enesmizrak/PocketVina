"""Summarize one complete native --profile stderr stream using only the standard library."""
import argparse
import json
from pathlib import Path

PREFIX = "PocketVina profile JSON: "


def _integer(value):
    return type(value) is int and value >= 0


def _duration(row):
    ns = row.get("duration")
    if row.get("units") != "ns":
        raise ValueError("expected nanoseconds")
    if row.get("clock") == "host_steady":
        if row.get("status") != "ok" or not _integer(ns):
            raise ValueError("invalid host duration")
        return ns
    if row.get("clock") != "opencl_device":
        raise ValueError("unknown clock")
    if row.get("status") in ("unavailable", "invalid", "command_failed"):
        if "duration" not in row or ns is not None:
            raise ValueError("unexpected duration for an unmeasured command")
        return None
    stamps = row.get("timestamps")
    if (row.get("status") != "ok" or not isinstance(stamps, list) or len(stamps) != 4
            or not all(_integer(t) for t in stamps) or sorted(stamps) != stamps
            or not _integer(ns) or ns != stamps[3] - stamps[2]):
        raise ValueError("invalid device timestamps or duration")
    return ns


def summarize(lines):
    """Keep only one aggregate per clock and phase. A partial sum is never a phase total."""
    header = device = end = None
    phases = {"host_steady": {}, "opencl_device": {}}
    count = 0
    for line in lines:
        if not line.startswith(PREFIX):
            continue
        row = json.loads(line[len(PREFIX):])
        if (not isinstance(row, dict) or end is not None or not _integer(row.get("schema_version"))
                or row["schema_version"] != 1 or not _integer(row.get("sequence")) or row["sequence"] != count):
            raise ValueError(f"unexpected profile record at sequence {count}")
        kind = row.get("type")
        if kind == "header" and not count:
            if not _integer(row.get("inputs")) or not _integer(row.get("lanes")) or not row["lanes"]:
                raise ValueError("invalid profile header")
            header = row
        elif header is None:
            raise ValueError("missing profile header")
        elif kind == "device" and device is None and row.get("programs") in ("source", "binary"):
            device = row
        elif kind == "phase" and isinstance(row.get("phase"), str) and row["phase"]:
            index = row.get("ligand")
            if type(index) is not int or not -1 <= index < header["inputs"]:
                raise ValueError("invalid ligand index")
            ns = _duration(row)
            stats = phases[row["clock"]].setdefault(row["phase"], {"total_ns": 0, "counts": {}})
            status = row["status"]
            stats["counts"][status] = stats["counts"].get(status, 0) + 1
            if ns is None:
                stats["total_ns"] = None
            elif stats["total_ns"] is not None:
                stats["total_ns"] += ns
        elif kind == "completion" and row.get("status") == "complete":
            if (not _integer(row.get("row_count")) or row["row_count"] != count
                    or not _integer(row.get("elapsed_ns")) or not _integer(row.get("parsed"))
                    or row["parsed"] > header["inputs"]):
                raise ValueError("invalid completion record")
            end = row
        else:
            raise ValueError(f"unexpected profile record at sequence {count}")
        count += 1
    if end is None or device is None:
        raise ValueError("missing or incomplete native profile")
    return {"header": header, "device": device, "completion": end, **phases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    try:
        with args.log.open(encoding="utf-8", errors="replace") as stream:
            print(json.dumps(summarize(stream), indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
