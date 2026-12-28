"""Check the prebuilt engine against the release platform and keep the system OpenCL loader external."""
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

PLATFORM = "manylinux_2_34_x86_64"


def payload(path: Path) -> dict[str, bytes]:
    """Only the wheel tag and the corresponding RECORD entries may change."""
    with ZipFile(path) as wheel:
        return {name: wheel.read(name) for name in wheel.namelist()
                if not name.endswith(("/", ".dist-info/WHEEL", ".dist-info/RECORD"))}


def prepare(dist: Path) -> None:
    original, = dist.glob("pocketvina-*-py3-none-linux_x86_64.whl")
    # The host's ICD loader may itself require a newer glibc than the engine.
    with tempfile.TemporaryDirectory(dir=dist) as work:
        subprocess.run(["auditwheel", "repair", "--plat", PLATFORM, "--only-plat",
                        "--exclude", "libOpenCL.so.1", "-w", work, str(original)], check=True)
        tagged, = Path(work).glob(f"pocketvina-*-py3-none-{PLATFORM}.whl")
        if payload(original) != payload(tagged):
            raise RuntimeError("The platform check changed the wheel payload or bundled a library")
        tagged.replace(dist / tagged.name)
        original.unlink()


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
