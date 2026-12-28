"""Merge RoboTwin task results into JSON/CSV without simulator dependencies."""

import argparse
import csv
import json
from pathlib import Path


def summarize(root):
    rows = []
    for path in sorted(root.glob("*/*/results.json")):
        data = json.loads(path.read_text())
        rows.append(
            {
                "setting": data["setting"],
                "task": data["task"],
                "status": data["status"],
                "successes": data["total_successes"],
                "completed": data["total_episodes"],
                "requested": data["episodes_requested"],
                "success_rate": data["success_rate"],
            }
        )
    totals = {}
    for setting in ("clean", "randomized"):
        group = [row for row in rows if row["setting"] == setting]
        count = sum(row["completed"] for row in group)
        success = sum(row["successes"] for row in group)
        totals[setting] = {"completed": count, "successes": success, "success_rate": success / count if count else None}
        print(
            f"{setting}: {success}/{count} successes; {sum(r['status'] == 'complete' for r in group)}/{len(group)} tasks complete"
        )
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps({"tasks": rows, "totals": totals}, indent=2) + "\n")
    if rows:
        with (root / "summary.csv").open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
