"""APE RMSE per scene, Success Ratio and mean RMSE as in the paper, Sec. V-B.

The criteria use the alignment of the README (evo_ape -a, no scale); the values with scale (evo_ape -as) are printed too."""
import argparse
import os
import re
import subprocess
import sys

import numpy as np


def load(path):
    return np.loadtxt(path).reshape(-1, 3, 4)


def ape(ref, est, scale=False):
    """RMSE after the best rigid (or similarity) alignment of est to ref (N x 3 positions)."""
    ref_c, est_c = ref - ref.mean(0), est - est.mean(0)
    u, d, vt = np.linalg.svd(ref_c.T @ est_c)
    s = np.diag([1, 1, np.sign(np.linalg.det(u) * np.linalg.det(vt))])
    if scale and est_c.any():
        est_c = est_c * (d @ np.diag(s)) / (est_c ** 2).sum()
    return float(np.sqrt(((ref_c - est_c @ (u @ s @ vt).T) ** 2).sum(1).mean()))


def constant_velocity(gt):
    """Repeat the first ground-truth motion for ever: what --trans_init knows without any registration."""
    first = np.vstack([gt[0], [0, 0, 0, 1]])
    second = np.vstack([gt[1], [0, 0, 0, 1]])
    step, pose, out = np.linalg.inv(first) @ second, np.eye(4), []
    for _ in range(len(gt)):
        out.append(pose[:3, 3])
        pose = pose @ step
    return np.array(out)


def evo_rmse(ref, est, align):
    text = subprocess.run(["evo_ape", "kitti", ref, est, align], capture_output=True, text=True, check=True).stdout
    return float(re.search(r"rmse\s+(\S+)", text).group(1))


def summary(name, errors, total):
    errors = np.array(errors)
    good = errors[errors < 5]
    mean = good.mean() if len(good) else float("nan")
    print(f"[demo] {name}: Success Ratio {len(good) / total:.3f} ({len(good)}/{total}), mean RMSE {mean:.3f} m, "
          f"median of all {np.median(errors):.3f} m, max {errors.max():.3f} m")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--occ", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--traj", required=True)
    parser.add_argument("--evo", type=int, default=3, help="compare the first n scenes with evo_ape")
    args = parser.parse_args()
    scenes = sorted(os.listdir(args.occ))
    rows, bad = [], []
    for scene in scenes:
        ref = os.path.join(args.gt, scene + ".kitti")
        est = os.path.join(args.traj, scene + ".txt")
        gt = load(ref)
        if not os.path.exists(est) or len(load(est)) != len(gt):
            bad.append(scene)
            continue
        pos = gt[:, :, 3]
        length = np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()
        row = [ape(pos, load(est)[:, :, 3]), ape(pos, load(est)[:, :, 3], scale=True), ape(pos, load(est[:-4] + ".raw")[:, :, 3]),
               ape(pos, constant_velocity(gt)), ape(pos, np.zeros_like(pos)), length]
        rows.append(row)
        note = f" (evo_ape -a {evo_rmse(ref, est, '-a'):.6f}, -as {evo_rmse(ref, est, '-as'):.6f})" if len(rows) <= args.evo else ""
        print(f"[demo] {scene}: {len(gt)} poses, {length:.1f} m, APE RMSE {row[0]:.6f} m, with scale {row[1]:.6f} m{note}; "
              f"raw z {row[2]:.3f}, constant velocity {row[3]:.3f}, standing still {row[4]:.3f}")
    if rows:
        table = np.array(rows)
        for i, name in enumerate(["OCC-VO", "OCC-VO, aligned with scale", "OCC-VO, z not set to 0", "constant velocity", "standing still"]):
            summary(name, table[:, i], len(scenes))
        moving = table[table[:, 5] > 20]
        if len(moving):
            summary("OCC-VO, scenes over 20 m", moving[:, 0], len(moving))
    errors = np.array(rows)[:, 0] if rows else np.array([np.inf])
    good = errors[errors < 5]
    ratio, mean = len(good) / len(scenes), good.mean() if len(good) else float("nan")
    # Limits fixed before the first replication run. The RMSE of Table I belongs to the 150 scenes.
    criteria = [(f"all {len(scenes)} scenes complete (missing or incomplete: {len(bad)} {bad[:5]})", not bad),
                (f"Success Ratio {ratio:.3f} in [0.973, 1.000] (paper 0.993)", ratio >= 0.973)]
    if len(scenes) == 150:
        criteria.append((f"mean RMSE without scale {mean:.3f} m in [0.119, 0.161] (paper 0.140)", 0.119 <= mean <= 0.161))
    for text, met in criteria:
        print(f"[demo] {'ok  ' if met else 'FAIL'} {text}")
    ok = all(met for _, met in criteria)
    print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
