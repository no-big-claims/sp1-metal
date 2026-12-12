import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from release_privacy import check_file, check_stream


class ReleasePrivacyTests(unittest.TestCase):
    def test_build_paths_in_binary_stream(self):
        check_stream(io.BytesIO(b"/Users/Shared/build/src.rs"))
        with self.assertRaisesRegex(ValueError, "home directory"):
            check_stream(io.BytesIO(b"/home/Shared/build/src.rs"))
        check_stream(io.BytesIO(b"/Users/runner/build/src.rs"), ("runner",))
        with self.assertRaisesRegex(ValueError, "home directory"):
            check_stream(io.BytesIO(b"/home/runner/build/src.rs"))
        check_stream(io.BytesIO(b"/home/runner/build/src.rs"), ("runner",))
        prefix = b"x" * (1024 * 1024 - 3)
        with self.assertRaisesRegex(ValueError, "home directory"):
            check_stream(
                io.BytesIO(prefix + b"/Users/personal/build/src.rs"), ("runner",)
            )
        with self.assertRaisesRegex(ValueError, "home directory"):
            check_stream(io.BytesIO(prefix + b"/home/personal/build/src.rs"))

    def test_owner_and_embedded_paths_in_compressed_release(self):
        for metadata, content, error in [
            ({"uname": "runner"}, b"proof", "ownership"),
            ({"gname": "staff"}, b"proof", "ownership"),
            ({"uid": 501}, b"proof", "ownership"),
            ({"gid": 20}, b"proof", "ownership"),
            ({"pax_headers": {"uname": "personal"}}, b"proof", "ownership"),
            (
                {"pax_headers": {"comment": "/Users/personal/src"}},
                b"proof",
                "home directory",
            ),
            ({}, b"binary\x00/Users/personal/work/src.rs", "home directory"),
            ({}, b"binary\x00/home/personal/work/src.rs", "home directory"),
            ({}, b"binary\x00/Users/runner/work/src.rs", None),
        ]:
            with (
                self.subTest(metadata=metadata, error=error),
                tempfile.TemporaryDirectory() as temp,
            ):
                path = Path(temp) / "backend.tar.gz"
                with tarfile.open(path, "w:gz") as archive:
                    info = tarfile.TarInfo("bin/prover")
                    for field, value in metadata.items():
                        setattr(info, field, value)
                    info.size = len(content)
                    archive.addfile(info, io.BytesIO(content))
                if error:
                    with self.assertRaisesRegex(ValueError, error):
                        check_file(path, ("runner",))
                else:
                    check_file(path, ("runner",))
