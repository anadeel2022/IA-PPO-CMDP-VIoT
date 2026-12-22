"""Verify and extract the independent ZIP archives into this directory."""
from pathlib import Path
import hashlib
import zipfile
import sys

ROOT = Path(__file__).resolve().parent
for line in (ROOT / "ARCHIVE_SHA256SUMS.txt").read_text().splitlines():
    expected, relative = line.split("  ", 1)
    archive = ROOT / relative
    actual = hashlib.sha256(archive.read_bytes()).hexdigest()
    if actual != expected:
        sys.exit(f"Checksum mismatch: {relative}")
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            target = (ROOT / item.filename).resolve()
            if not target.is_relative_to(ROOT):
                sys.exit(f"Invalid archive member: {item.filename}")
            if target.exists() and target.read_bytes() != z.read(item):
                sys.exit(f"Refusing to overwrite changed file: {target}")
        z.extractall(ROOT)
    print(f"Verified and extracted: {relative}")
