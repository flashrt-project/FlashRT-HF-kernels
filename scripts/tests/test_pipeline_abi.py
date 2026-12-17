import subprocess
import tempfile
from pathlib import Path
import unittest

from scripts.check_pipeline_abi import inspect_elf, violations


class DynamicAbiTest(unittest.TestCase):
    def test_versions(self):
        allowed = {"GLIBC": ["2.28"]}
        stable = {"PyLong_FromLong": (3, 2), "_Py_NoneStruct": (3, 2), "PyNew": (3, 10)}
        self.assertEqual(violations(["malloc@GLIBC_2.28", "_Py_NoneStruct",
                                    "PyLong_FromLong"], allowed, stable), [])
        self.assertEqual(violations(["PyNew", "PyPrivate", "f@GLIBC_2.34"], allowed, stable),
                         ["manylinux_2_28: f@GLIBC_2.34", "newer than Python 3.9: PyNew",
                          "non-abi3: PyPrivate"])

    def test_stripped_dynamic_import(self):
        with tempfile.TemporaryDirectory() as root:
            lib = Path(root) / "probe.so"
            subprocess.run(["cc", "-shared", "-s", "-fPIC", "-x", "c", "-", "-o", str(lib)],
                           input="extern void PyPrivate(void); void f(void) { PyPrivate(); }",
                           check=True, text=True)
            self.assertEqual(inspect_elf(lib, {}, {})["violations"], ["non-abi3: PyPrivate"])
            lib.write_bytes(b"")
            with self.assertRaises(ValueError):
                inspect_elf(lib, {}, {})


if __name__ == "__main__":
    unittest.main()
