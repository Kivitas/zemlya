"""Regenerate configs/<name>.json from the PRESETS in zemlya/config.py (the single source of truth).

    python scripts/gen_configs.py
"""
import glob
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from zemlya.config import PRESETS, ZemlyaConfig  # noqa: E402

CONFIG_DIR = os.path.join(ROOT, "configs")


def main() -> None:
    for name in PRESETS:
        path = os.path.join(CONFIG_DIR, f"{name}.json")
        ZemlyaConfig.preset(name).to_json(path)
        print(f"wrote {os.path.relpath(path, ROOT)}")
    # report stale files that no longer correspond to a preset
    for path in sorted(glob.glob(os.path.join(CONFIG_DIR, "*.json"))):
        if os.path.splitext(os.path.basename(path))[0] not in PRESETS:
            print(f"warning: {os.path.relpath(path, ROOT)} has no matching preset", file=sys.stderr)


if __name__ == "__main__":
    main()
