"""Run offline tests and attach failure tracebacks to GitHub check annotations."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if __name__ == '__main__':
    suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    for case, traceback in result.failures + result.errors:
        message = traceback.replace('%', '%25').replace('\r', '%0D').replace('\n', '%0A')
        title = case.id().replace('%', '%25').replace(',', '%2C').replace(':', '%3A')
        print(f'::error title={title}::{message}', flush=True)
    raise SystemExit(not result.wasSuccessful())
