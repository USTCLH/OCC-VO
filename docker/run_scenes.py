"""Run OCC-VO on all scenes of a directory; finished scenes are skipped, so it can be resumed."""
import argparse
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

VARIANTS = {  # name: (extra run.py arguments, environment)
    "main": (["--pres_map", ""], {}),
    "presmap": ([], {}),
    "init": (["--pres_map", ""], {}),
    "init_thr05": (["--pres_map", "", "--threshold", "0.5"], {}),
    "init_paperp": (["--pres_map", ""], {"VARIANT_PINDEX": "paper"}),
    "search": (["--pres_map", ""], {"VARIANT_START": "search"}),
    "init_nopfilter": (["--pres_map", "", "--threshold", "0"], {}),
}


def run(scene, args, deadline):
    final = os.path.join(args.out, scene + ".txt")
    if os.path.exists(final):
        return
    if time.time() > deadline:
        print(f"[demo] {scene}: not started, time limit; run again to resume")
        return
    extra, env = VARIANTS[args.variant]
    frames = len(os.listdir(os.path.join(args.occ, scene)))
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        cmd = [sys.executable, "docker/run_one.py", "--input", os.path.join(args.occ, scene), "--output_traj", tmp]
        cmd += extra
        if args.variant.startswith("init"):
            cmd += ["--trans_init", os.path.join(args.gt, scene + ".kitti")]
        start = time.time()
        raw = os.path.join(tmp, "raw")
        with open(os.path.join(args.out, scene + ".log"), "w") as log:
            code = subprocess.run(cmd, env={**os.environ, **env, "RAW_POSES": raw}, stdout=log,
                                  stderr=subprocess.STDOUT, check=False).returncode
        seconds = time.time() - start
        if code == 0:
            os.replace(raw, os.path.join(args.out, scene + ".raw"))
            os.replace(os.path.join(tmp, scene + ".txt"), final)
    print(f"[demo] {scene}: exit {code}, {frames} frames, {seconds:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--occ", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--variant", default="main", choices=sorted(VARIANTS))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--minutes", type=float, default=50)
    parser.add_argument("--every", type=int, default=1, help="only every n-th scene of the sorted list")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    deadline = time.time() + 60 * args.minutes
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda scene: run(scene, args, deadline), sorted(os.listdir(args.occ))[::args.every]))


if __name__ == "__main__":
    main()
