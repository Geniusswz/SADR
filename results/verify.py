"""Check aggregate tables and curve coordinates. Run with standard Python 3.8+."""

import csv
import hashlib
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def require(ok, label):
    if not ok:
        raise ValueError(label)


def close(actual, expected, label, atol=2e-6):
    require(
        math.isclose(float(actual), float(expected), abs_tol=atol),
        f"{label}: {actual} vs {expected}",
    )


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def check():
    manifest = ROOT / "SHA256SUMS"
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            digest, name = line.split("  ", 1)
            require(Path(name).name == name, name)
            require(
                hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
            )

    splits = {r["split"]: r for r in read("splits")}
    cohorts = {r["dataset"]: r for r in read("cohorts")}
    require(len(splits) == 6 and len(cohorts) == 2, "split counts")
    for d, row in cohorts.items():
        for key in ["test_cases", "test_teeth"]:
            require(
                sum(int(s[key]) for s in splits.values() if s["dataset"] == d)
                == int(row[key]),
                key,
            )

    folds = read("fold_scores")
    require(
        len(folds) == len({(r["split"], r["model"]) for r in folds}) == 84, "fold rows"
    )
    scores = {}
    for r in read("scores"):
        d, m, k = r["dataset"], r["model"], r["metric"]
        scores[d, m, k] = float(r["estimate"])
        require(float(r["lower95"]) <= float(r["upper95"]), "interval")
        weights = "test_teeth"
        if k in ("Dice", "recall"):
            weights = "dice_teeth"
        if k == "ThinR" or k.startswith("R@"):
            weights = "thin_recall_teeth"
        rows = [a for a in folds if a["dataset"] == d and a["model"] == m]
        require(len(rows) == (5 if d == "Pulpy3D" else 1), "fold count")
        w = [int(splits[a["split"]][weights]) for a in rows]
        close(
            sum(float(a[k]) * n for a, n in zip(rows, w)) / sum(w),
            scores[d, m, k],
            (d, m, k),
        )
    require(len(scores) == 224, "score count")

    differences = {}
    for r in read("contrasts"):
        d, c, k = r["dataset"], r["contrast"], r["metric"]
        if c == "(SADR - SADR-Near) - (SADR-Wide - Relations)":
            diff = (
                scores[d, "SADR", k]
                - scores[d, "SADR-Near", k]
                - scores[d, "SADR-Wide", k]
                + scores[d, "Relations", k]
            )
        else:
            first, second = c.split(" - ")
            diff = scores[d, first, k] - scores[d, second, k]
        close(diff, r["estimate"], (d, c, k), atol=3e-6)
        require(float(r["lower95"]) <= float(r["upper95"]), "paired interval")
        differences[d, c, k] = float(r["estimate"])
    require(len(differences) == 320, "contrast count")
    for r in read("sensitivity"):
        close(
            r["thin_AP_diff_pp"],
            differences[r["dataset"], r["contrast"], "AP"],
            "sensitivity",
        )

    for name, x, y, n in [
        ("precision_recall", "thin_recall_pct", "precision_pct", 501),
        ("matched_fp", "mean_fp_per_tooth", "mean_thin_recall_pct", 301),
    ]:
        curves = {}
        for r in read(name):
            d, m = r["dataset"], r["model"]
            u, v = float(r[x]), float(r[y])
            require(0 <= v <= 100.000001, name)
            curves.setdefault((d, m), []).append(u)
            if name == "matched_fp" and u.is_integer():
                key = (d, m, f"R@{int(u)}")
                if key in scores:
                    close(v, scores[key], key)
        require(len(curves) == 10, name)
        for grid in curves.values():
            require(len(grid) == n and len(set(grid)) == n, name)
            for j, u in enumerate(grid):
                close(u, j / (5 if n == 501 else 10), name)
    for r in read("block_coverage"):
        total = int(r["test_teeth"]) * 8192 * 125
        require(
            total
            == int(r["total_readings"])
            == int(r["sampled_readings"]) + int(r["unsampled_readings"]),
            "block counts",
        )
        close(
            100 * int(r["unsampled_readings"]) / total, r["unsampled_pct"], "coverage"
        )
    for r in read("profile_means"):
        if int(r["offset_voxels"]) == 0:
            close(r["mean_difference_from_center"], 0, "center profile")
    for r in read("efficiency"):
        require(
            float(r["median_ms_per_tooth"]) > 0 and float(r["peak_MiB"]) > 0,
            "efficiency",
        )
    print("Verified 84 model/split rows, 224 scores, 320 contrasts and 20 curves.")


if __name__ == "__main__":
    check()
