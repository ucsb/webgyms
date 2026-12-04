"""Convert Playwright traces to (screenshot, action, screenshot) training pairs."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Iterator


def convert_trace(trace_path: str, output_dir: str) -> int:
    """
    Extract training pairs from a Playwright trace .zip file.

    Playwright traces contain:
    - Screenshots at every action
    - Action metadata (type, target, coordinates)
    - Network events and DOM snapshots

    We extract only: (before_screenshot, action, after_screenshot)

    Returns the number of transitions extracted.
    """
    trace = Path(trace_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    count = 0
    with zipfile.ZipFile(trace, "r") as zf:
        # Playwright traces contain:
        # - trace.trace (JSON events)
        # - resources/ (screenshots as SHA-based PNGs)
        events = []
        screenshots = {}

        for name in zf.namelist():
            if name.endswith(".trace"):
                for line in zf.read(name).decode().strip().split("\n"):
                    if line.strip():
                        events.append(json.loads(line))
            elif name.startswith("resources/") and name.endswith(".png"):
                screenshots[name] = name

        # Extract action events with their before/after screenshots
        actions = [e for e in events if e.get("type") == "action"]

        for i, action in enumerate(actions):
            record = {
                "step": i,
                "action_type": action.get("method", ""),
                "params": action.get("params", {}),
                "timestamp": action.get("startTime", 0),
            }

            # Extract screenshots referenced by this action
            before_key = action.get("beforeSnapshot")
            after_key = action.get("afterSnapshot")

            if before_key and f"resources/{before_key}.png" in screenshots:
                img_name = f"{i:04d}_before.png"
                zf.extract(f"resources/{before_key}.png", out)
                (out / f"resources/{before_key}.png").rename(out / img_name)
                record["before_image"] = img_name

            if after_key and f"resources/{after_key}.png" in screenshots:
                img_name = f"{i:04d}_after.png"
                zf.extract(f"resources/{after_key}.png", out)
                (out / f"resources/{after_key}.png").rename(out / img_name)
                record["after_image"] = img_name

            with open(out / f"{i:04d}.json", "w") as f:
                json.dump(record, f, indent=2)
            count += 1

        # Clean up extracted resources dir
        resources = out / "resources"
        if resources.exists():
            import shutil
            shutil.rmtree(resources)

    return count
