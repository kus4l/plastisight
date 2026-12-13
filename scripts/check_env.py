"""Print what this machine can run. Use it after setup on each machine (Windows PC, Mac, Colab).

    python scripts/check_env.py

It does not train anything and does not write to the experiment log.
"""

from __future__ import annotations

import json

from plastisight.config import load_config
from plastisight.device import pick_device
from plastisight.runlog import git_info, hardware_info, package_versions


def main() -> None:
    config = load_config()
    print("PlastiSight environment check")
    print("-----------------------------")
    print("Hardware:", json.dumps(hardware_info(), indent=2))
    print("Device chosen for device=auto:", pick_device(config["device"]))
    print("Git:", git_info())
    versions = package_versions()
    print("Tracked libraries installed:", json.dumps(versions, indent=2) if versions else "none")
    if "torch" not in versions:
        print("\nNote: PyTorch is not installed. That's fine for Steps 1-3; see docs/setup.md.")


if __name__ == "__main__":
    main()
