"""Print the counts behind tests/test_core.py::test_enumeration_against_brute_force (enumeration vs brute force).

  python examples/check_bruteforce.py      # writes nothing; redirect to figures/check_bruteforce.log
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, os.path.join(HERE, '..', 'tests'))
from supercell_count import enumerate_matches  # noqa: E402
from test_core import CASES, _brute_force  # noqa: E402

for l1, l2, eps, area, kind in CASES:
    fast = len(enumerate_matches(l1, l2, eps, area, kind))
    slow = _brute_force(l1, l2, eps, area, kind)
    wide = _brute_force(l1, l2, eps, area, kind, slack=1.5)
    print(f'{l1} / {l2}  eps={eps} area={area} {kind}: enumeration {fast}, brute force {slow}, '
          f'brute force with 1.5x annuli {wide}  {"OK" if fast == slow == wide else "MISMATCH"}', flush=True)
