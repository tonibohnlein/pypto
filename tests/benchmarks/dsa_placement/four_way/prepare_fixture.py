"""Materialize one archived rotation harness in a fresh run directory."""

import argparse
import json
import shutil
from pathlib import Path


def main():
    source = Path(__file__).resolve().parent
    fixtures = json.loads((source / "fixtures.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=sorted(fixtures))
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    for name, value in fixtures[args.label].items():
        target = args.destination / name
        if name.endswith(".py"):
            shutil.copyfile(source / value, target)
        else:
            target.write_text(json.dumps(value, indent=2) + "\n")
    shutil.copyfile(source / "rotation.py", args.destination / "rotation.py")


if __name__ == "__main__":
    main()
