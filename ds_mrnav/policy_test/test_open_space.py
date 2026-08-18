"""One-command DS-MRNav demonstration in an obstacle-free world."""

from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
for source_root in (REPOSITORY_ROOT, REPOSITORY_ROOT / 'gym_env'):
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

from ds_mrnav.policy_test.policy_test import OPEN_SPACE_SCENARIO, run_scenario


if __name__ == '__main__':
    run_scenario(OPEN_SPACE_SCENARIO)
