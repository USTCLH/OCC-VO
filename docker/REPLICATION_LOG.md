---
venue: ICRA
year: 2024
repo: USTCLH__OCC-VO
url: https://github.com/USTCLH/OCC-VO
commit: 5edc2f2
paper: "OCC-VO: Dense Mapping via 3D Occupancy-Based Visual Odometry for Autonomous Driving"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, Dockerfile.dockerignore, docker/ (run_demo.sh, run_scenes.py, run_one.py, evaluate.py, fetch_data.sh)
base_image: python:3.8-slim-bookworm
gpu_required: "no"
data: "bundled (3 scenes); downloaded from the authors' Drive: TPV-Former occupancy of 150 scenes (447 MB) and ground truth (16 MB)"
demo: runs the authors' run.py on the 3 bundled nuScenes scenes and computes the APE; with the downloaded data, on all 150 validation scenes
run_command: docker build -t osrr/ustclh__occ-vo:demo . && docker run --rm --init --network none osrr/ustclh__occ-vo:demo
result: partial
result_detail: "150/150 scenes run. Default settings: Success Ratio 0.940, mean RMSE 0.379 m (paper 0.993 / 0.140 m). With the optional --trans_init (first motion from ground truth): 0.993, 0.195 m; the same trajectories aligned with scale (evo_ape -as): 0.993, 0.140 m, equal to Table I, found after the runs"
fixes: numpy pinned below 1.24 (np.bool); rosbags pinned to 0.9.15 for evo 1.26.0; system libraries for Open3D
image_size: 1.17 GB
build_minutes: 5
work_minutes: 275
date: "2026-12-28"
---

## Summary

The method runs on all 150 nuScenes validation scenes with the authors' own occupancy data and their Open3D wheel, but
the numbers of Table I are not reached with the configuration fixed in advance. With default settings 141 scenes succeed
(0.940; paper 0.993) with a mean RMSE of 0.379 m (paper 0.140 m). With `--trans_init`, which takes the first motion from
the ground truth, the Success Ratio equals the paper's (149/150 = 0.993), but the mean RMSE is 0.195 m, 39 % above it.
Later we found that the same `--trans_init` trajectories give exactly Table I (0.993, 0.140 m) if the alignment also
corrects the scale (`evo_ape -as`); see "Test of this branch". The criterion and the result "partial" were not changed.

## Repository

Registration and mapping only (`run.py`, `OCC_VO.py`). TPV-Former is not included; its saved output is the input here, so
the image-to-occupancy step was not replicated. The Semantic Label Filter is only in the authors' compiled Open3D wheel
(0.15.2+f17d4d20, MIT); its source is not in the repository. The repository has no licence file. The data derive from
nuScenes and are fetched at run time; the image contains only the 3 sample scenes of the repository.

## Steps

1. Criterion written before the first run: default `run.py` with the authors' wheel and without `--trans_init`, because
   the paper never mentions a start motion from ground truth. `success` needed all 150 scenes, Success Ratio in
   [0.973, 1.000] and mean RMSE in [0.119, 0.161] m.
2. Metric from Sec. V-B: a scene succeeds if its APE is below 5 m, and the RMSE is computed after filtering out the
   failures. Read here as the mean of the per-scene RMSE over successful scenes, with SE(3) alignment without scale.
3. Build: `OCC_VO.py` uses `np.bool`, so numpy was pinned to 1.23.5. `evo_ape` first stopped with
   `No module named 'rosbags.serde.serdes'`; fixed with rosbags 0.9.15.
4. The presentation map was turned off (`--pres_map ""`). The trajectories of the 3 bundled scenes are byte-identical with
   it on and off, and it is not used by the registration.
5. All 150 scenes, default settings, then all 150 with `--trans_init`, in resumed containers of at most 50 min.
   6019 frames each; every trajectory has as many poses as the ground truth.
6. Plain Open3D 0.15.2 on the 3 bundled scenes. The first attempt lacked scikit-learn; the second ran.

## Result

| 150 scenes | Success Ratio | mean RMSE of successes [m] | median of all [m] | worst [m] |
|---|---|---|---|---|
| Paper, Table I | 0.993 | 0.140 | - | - |
| Default (main configuration) | 0.940 (141) | 0.379 | 0.176 | 53.0 |
| `--trans_init` (addition) | 0.993 (149) | 0.195 | 0.151 | 12.8 |
| Constant velocity from the first two GT poses | 0.173 (26) | 2.029 | 13.270 | 56.9 |
| Standing still | 0.093 (14) | 0.181 | 31.114 | 69.3 |

- The own APE code agrees with `evo_ape` to 6 decimals on the 3 bundled scenes.
- Of the 9 default failures, 8 succeed with `--trans_init`; scene-1068 fails in both (12.83 m). On the 141 scenes that
  succeed in both, the mean RMSE is 0.379 m by default and 0.194 m with `--trans_init`.
- Scene-0268 by default is just inside the limit at 4.98 m (0.49 m with `--trans_init`). The two trajectories already
  differ by 5.6 m at the second frame. This fits a start guess of 0.5 m that is too short for a fast car, given a
  coarse matching distance of 1 m. Only this scene was looked at.
- The baselines show skill in the registration: 135 scenes are longer than 20 m, and there OCC-VO reaches 0.933 by
  default and 0.993 with `--trans_init`. The low mean of "standing still" covers only 14 scenes that hardly move.
- The ground truth has z = 0 everywhere and `run.py` writes z = 0. Without that step the mean RMSE is 0.385 m (default)
  and 0.205 m (`--trans_init`), so zeroing z helps only a little.

Bundled scenes, APE RMSE [m]:

| Scene | wheel, default | wheel, `--trans_init` | plain, default | plain, `--trans_init` |
|---|---|---|---|---|
| 0101 | 0.214 | 0.212 | 0.225 | 0.225 |
| 0268 | 4.982 | 0.494 | 4.815 | 0.423 |
| 0269 | 0.173 | 0.193 | 0.176 | 0.176 |

Three scenes are too few to judge the Semantic Label Filter.

In the first replication the script's PASS did not check the RMSE. It printed FAIL for the default run on 150 scenes, and
PASS for `--trans_init` and for the 3 bundled scenes. The script in this branch prints each criterion and, for 150 scenes,
also checks the RMSE with the limits of step 1, so it now prints FAIL for `--trans_init` too.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/USTCLH__OCC-VO.git
cd USTCLH__OCC-VO
docker build -t osrr/ustclh__occ-vo:demo .
docker run --rm --init --network none osrr/ustclh__occ-vo:demo          # 3 bundled scenes, about 5 min
bash docker/fetch_data.sh <data>                                         # 464 MB, 3.8 GB unpacked
mkdir -p <out>                                                           # one directory per variant
docker run --rm --init --network none --user "$(id -u):$(id -g)" -v <data>:/data:ro -v <out>:/out \
  -e VARIANT=main osrr/ustclh__occ-vo:demo bash docker/run_demo.sh /data/tpv /data/gt_sample /out
```

It stops starting scenes after 50 min; repeat the command to resume. `VARIANT=init` uses `--trans_init`.

## Limitations / notes

- The paper does not say how the first motion was set, or whether the scale was corrected. That Table I used `--trans_init`
  and `-as` is an inference from equal numbers.
- Table II (ablation): only the row without the Voxel PFilter was run (see "Test of this branch"). The other rows were not run. Table IV needs Occ3D ground truth (nuScenes terms) and was not
  attempted. The ORB-SLAM3 and DROID-SLAM rows were not run either.
- Time: 1.9 s per frame (default) and 2.8 s (`--trans_init`) with one thread per scene, two scenes at once and other jobs
  on the machine (load 1.4 to 6). This is not comparable with the paper's 371 ms.
- `--pres_map` and `--pres_z0` are `type=bool`, so `--pres_map False` still means True; an empty string turns it off.

## Reviewer note (2026-12-28)

The errors of all 300 trajectories were computed again with separate code; success ratios, mean, median and largest errors
agree. A few scenes raise the mean: 12 successful scenes by default, and 2 with `--trans_init`, have an error between 1 and
5 m. Without them the means are 0.229 m and 0.178 m, still above the paper's 0.140 m.

## Test of this branch

2026-12-28, on a second computer, with 1.5 to 3 CPUs (2 or 3 scenes at once). A shared machine; no GPU.

**Same numbers as before.**

| 150 scenes | Success Ratio | mean RMSE of successes [m], `-a` | mean RMSE of successes [m], `-as` |
|---|---|---|---|
| Paper, Table I | 0.993 | 0.140 (alignment not stated) | |
| Default | 0.940 (141) | 0.379 | 0.345 (0.947, 142 successes) |
| `--trans_init` | 0.993 (149) | 0.195 | **0.140** |

There are again 9 failures by default, and only scene-1068 with `--trans_init`. The 3 bundled scenes by default: 0.214, 4.982 and 0.173 m. The RMSE is computed by
`evo` itself on all 150 scenes, without scale (`-a`, as in the README) and with scale (`-as`); 0.1403 m before rounding.

**Alignment with scale.** We looked for a reading of the metric that gives 0.140 m. With the `--trans_init` trajectories
(success judged without scale; means over the 149 successes unless stated):

| Reading | [m] |
|---|---|
| RMSE per scene, SE(3) (the preset reading) | 0.195 |
| RMSE per scene, with scale | 0.140 |
| RMSE per scene in 2D | 0.195 |
| RMSE per scene, only the first poses aligned | 1.034 |
| mean / median / maximum / standard deviation of the APE per scene | 0.175 / 0.163 / 0.375 / 0.082 |
| RMSE per scene divided by sqrt(3) | 0.113 |
| relative error between frames | 0.084 |
| all frames pooled / RMS of the scene values | 0.276 / 0.275 |
| median of the successes / of all scenes | 0.149 / 0.149 |
| mean with a failure limit of 1, 2 or 3 m | 0.178 / 0.195 / 0.195 |

Only the alignment with scale agrees, and the Success Ratio stays the same. It is plausible, because ORB-SLAM3 with one
camera has no scale. But we tried many readings after the runs, so one can agree by chance, and the README shows `-a`.
In issue #2 the authors confirm the mean over the 150 scenes, and in issue #7 that the released parameters were used.

**A check of this reading with Table II.** Before the run we chose the row with the Semantic Label Filter and the Dynamic
Object Filter but without the Voxel PFilter (0.980 / 0.173 m), run as `--trans_init --threshold 0` (`VARIANT=init_nopfilter`;
the way to switch the filter off is our choice). The reading counts as confirmed if the Success Ratio agrees within one
scene, and the RMSE with scale is within 0.02 m of 0.173 and closer than without scale. Result with scale (also for the
success): 0.980 (147) and 0.185 m, so confirmed, but not equal to the last digit. Without scale: 0.973 (146) and 0.216 m.

**The first motion.** By default the first motion is guessed as 0.5 m. In 40 of the 150 scenes the first estimated step is
wrong by more than 1 m, always too short; in these scenes the car moves 2 m or more in the first 0.5 s. 8 of the 9 failures
are among them (the other is scene-1068). The 109 successes with a correct first step have a mean of 0.166 m. We noticed this after the runs.

**A start without ground truth** (extra, our own idea, fixed before its run). The coarse registration of the first two frames
is tried from 0, 1, ..., 10 m forward, and the best fitness is taken (`VARIANT=search`). On all 150 scenes: Success Ratio
0.987 (148; scenes 0797 and 1068 fail), mean RMSE 0.215 m, with scale 0.161 m.

**Threshold of the Voxel PFilter** (extra). The paper defines the p-Index as f / (t - t0) and keeps voxels above 0.5. The
code divides `observe` by `round`. At the first sight `observe` is 0 and `round` is 1, `round` grows by 1 per frame, and
`observe` by the number of further points in the voxel. So the two values are not on the same scale. The code also keeps
voxels with `observe` >= 5, and lowers the threshold until a quarter of the points stay. We chose two settings from
the text of the paper before running them, on every fifth scene, with `--trans_init`:

| 30 scenes, `--trans_init` | successes | mean RMSE, `-a` [m] | with scale [m] |
|---|---|---|---|
| Released (threshold 1) | 30 | 0.212 | 0.153 |
| `--threshold 0.5` (`VARIANT=init_thr05`) | 30 | 0.160 | 0.114 |
| Formula of the paper, > 0.5 (`VARIANT=init_paperp`) | 29 | 0.136 | 0.105 |

`--threshold 0.5` on all 150 scenes: 0.993 (149), 0.170 m, with scale 0.127 m. It is better than the released value in 105
of the 149 common successes and worse in 44. The formula of the paper was not run on all scenes: once the released settings
gave 0.140 m with scale, it was no longer needed to explain Table I. Scene-0797 failed there. For the same reason we
dropped a planned combination of the start search with `--threshold 0.5`.

**Changed files.** `evaluate.py` prints each criterion, checks the RMSE for 150 scenes, and adds the values with scale.
`run_scenes.py` and `run_one.py` have the variants above; untested switches for other filters were removed.

**Final test**, from a fresh clone of this branch: image built, 1.17 GB. The default demo
(3 scenes) took 3 minutes and ended with `PASS`: 0.214, 4.982 and 0.173 m, so scene-0268 is just below the limit of 5 m.
For the 150 scenes we did not compute the trajectories again; the evaluation of the stored ones prints the values above
and ends with `FAIL`, by default (Success Ratio and RMSE) and with `--trans_init` (RMSE without scale). The variants
`search`, `init` and `init_nopfilter` give identical trajectory files on the 3 sample scenes, and `init_paperp` on one
scene of the subset, compared with the runs above.
