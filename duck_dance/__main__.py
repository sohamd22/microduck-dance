"""Make a simulated Microduck dance.

python -m duck_dance griddy    # film one dance, next to its clip if that is in clips/
python -m duck_dance           # film them all next to their clips and join them up
python -m duck_dance --test    # count falls
"""

import argparse

from duck_dance.check import check
from duck_dance.paths import DANCES
from duck_dance.video import everything, make


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dance", nargs="?", help="a name from dances/, or nothing for all of them")
    parser.add_argument("--test", action="store_true", help="count falls instead of filming")
    args = parser.parse_args()
    if args.test:
        names = [args.dance] if args.dance else sorted(path.stem for path in DANCES.glob("*.json"))
        raise SystemExit(0 if check(names) else 1)
    print(make(args.dance) if args.dance else everything())


if __name__ == "__main__":
    main()
