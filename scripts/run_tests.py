"""Run the test suite and fail when any test is skipped.

The real-audio tests skip themselves when numpy is missing, which is right for a
developer without the audio extra but wrong for CI: a skipped test is a test that
is not running. CI uses this wrapper so a missing extra fails the build.
"""

from __future__ import annotations

import sys
import unittest


def main() -> int:
    suite = unittest.defaultTestLoader.discover("tests")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.skipped:
        print(f"\n{len(result.skipped)} test(s) skipped; install the audio extra so they run", file=sys.stderr)
        for test, reason in result.skipped:
            print(f"  skipped: {test} ({reason})", file=sys.stderr)
        return 1
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
