<div align="center">   

# OCC-VO: Dense Mapping via 3D Occupancy-Based Visual Odometry for Autonomous Driving
</div>

# Abstract 

Visual Odometry (VO) plays a pivotal role in autonomous systems, with a principal challenge being the lack of depth information in camera images. This paper introduces OCC-VO, a novel framework that capitalizes on recent advances in deep learning to transform 2D camera images into 3D semantic occupancy, thereby circumventing the traditional need for concurrent estimation of ego poses and landmark locations. Within this framework, we utilize the TPV-Former to convert surround view cameras' images into 3D semantic occupancy. Addressing the challenges presented by this transformation, we have specifically tailored a pose estimation and mapping algorithm that incorporates Semantic Label Filter, Dynamic Object Filter, and finally, utilizes Voxel PFilter for maintaining a consistent global semantic map. Evaluations on the Occ3D-nuScenes not only showcase a 20.6% improvement in Success Ratio and a 29.6% enhancement in trajectory accuracy against ORB-SLAM3, but also emphasize our ability to construct a comprehensive map.

[arXiv](https://arxiv.org/abs/2309.11011) 
[IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/10611516/)

**Here are our [demo.mp4](https://drive.google.com/file/d/19PJcGKtTDNeHtML7I6L5uIMSZDbbJt23/view?usp=drive_link) about OCC-VO.**

# News
- **[2024/05/29]** We have released our code.
- **[2024/02/01]** OCC-VO is accepted to ICRA 2024!

# Pipeline
![OCC-VO pipeline](figure/pipeline.png)

# Getting Started
**1. Create a conda virtual environment and activate it.**
```shell
conda create -n occvo python=3.8 -y
conda activate occvo
```

**2. You can download our open3d.whl for Python 3.8 from [this link](https://drive.google.com/drive/folders/18PW9KanUN5mwKxRWn3XcFitpvRCXg4Lk?usp=drive_link). This version includes the Semantic Label Filter, a feature we've developed.**
```shell
pip install open3d-0.15.2+f17d4d20-cp38-cp38-manylinux_2_31_x86_64.whl
```

> **Note on Semantic Label Filter:** The source diff against Open3D `f17d4d20` was not preserved. To re-implement it on another Open3D version, note that `OCC_VO.py` maps the 17 semantic classes to 17 distinct RGB values in `PointCloud.colors_`, and the custom wheel simply checks color equality inside `registration_generalized_icp` to skip point pairs with mismatched semantic labels (Eq. 3 in the paper).

**It is ok if you want to use original open3d.**
```shell
pip install open3d
```

**3. We provide the [occupancy data](https://drive.google.com/drive/folders/18PW9KanUN5mwKxRWn3XcFitpvRCXg4Lk?usp=drive_link) of 150 scenes from the nuscenes validation set used in our experiments.**

# Running
**Here is a usage example (without ground-truth initialization). Output trajectory and map data.**
```shell
python run.py \
    --input sample/occupancy/scene-0101 \
    --output_traj output \
    --output_map output
```
When `--trans_init` is not provided, `run.py` by default performs a ground-truth-free coarse GICP search over `0..10 m` forward motion on the first frame (adapted from `search_start` contributed in [#8](https://github.com/USTCLH/OCC-VO/pull/8)). You can pass `--init_dist 0.5` to restore the original fixed `0.5 m` initialization, or `--pres_map False` to skip building the denser presentation map for faster trajectory-only runs.

**To reproduce Table I of the paper, pass `--trans_init`, which uses the first two ground-truth poses to initialize the first-frame motion:**
```shell
python run.py \
    --input sample/occupancy/scene-0101 \
    --trans_init sample/trajectory/scene-0101.kitti \
    --output_traj output \
    --output_map output
```


**For more specific parameter details, please refer to the argparse description in [run.py](run.py).**

# Visualization
**After the program is finished, you can use [visual.py](visual.py) to visualize the trajectory and map.**
```shell
python visual.py  \
    --voxel_size 0.4 \
    --traj ./output/scene-0101.txt \
    --map ./output/scene-0101.npy
```

# Evaluation
**1. Install evo tools** (on Python 3.8, `evo==1.26.0` requires `rosbags==0.9.15`):
```shell
pip install evo==1.26.0 rosbags==0.9.15
```

**2. Use `evo_ape` for evaluation:**
```shell
# SE(3) rigid alignment (without scale)
evo_ape kitti \
    sample/trajectory/scene-0101.kitti \
    output/scene-0101.txt \
    -a

# Sim(3) alignment (with scale, as used alongside monocular baselines in Table I)
evo_ape kitti \
    sample/trajectory/scene-0101.kitti \
    output/scene-0101.txt \
    -as
```
Across all 150 Occ3D-nuScenes validation scenes with `--trans_init`, OCC-VO achieves a Success Ratio of **0.993** (149/150) with a mean APE RMSE of **0.195 m** (`-a`, without scale) and **0.140 m** (`-as`, with scale, matching Table I). Without ground-truth initialization (using the default first-frame search), it achieves a Success Ratio of **0.987** (148/150) with **0.215 m** (`-a`) / **0.161 m** (`-as`).

# Docker & Independent Replication
A CPU-only Docker environment and batch evaluation scripts (contributed by Enric Cervera via the [OpenSourceRoboticsRepos](https://github.com/OpenSourceRoboticsRepos) initiative in [#8](https://github.com/USTCLH/OCC-VO/pull/8)) are included:
```shell
docker build -t occvo:demo .
docker run --rm --init --network none occvo:demo  # 3 sample scenes

# All 150 validation scenes (464 MB download, ~4 GB unpacked)
bash docker/fetch_data.sh ../occvo_data
mkdir -p ../occvo_out
docker run --rm --init --network none --user "$(id -u):$(id -g)" -e VARIANT=init \
    -v "$PWD/../occvo_data:/data:ro" -v "$PWD/../occvo_out:/out" occvo:demo \
    bash docker/run_demo.sh /data/tpv /data/gt_sample /out
```
See the full independent replication report at [OpenSourceRoboticsRepos/USTCLH__OCC-VO](https://github.com/OpenSourceRoboticsRepos/USTCLH__OCC-VO/blob/osrr-replication/docker/REPLICATION_LOG.md).

# License
This project is released under the [MIT License](LICENSE).

# Citation
If you find this project helpful, please consider citing the following paper:
```
@inproceedings{li2024occ-vo,
  title={Occ-vo: Dense mapping via 3d occupancy-based visual odometry for autonomous driving},
  author={Li, Heng and Duan, Yifan and Zhang, Xinran and Liu, Haiyi and Ji, Jianmin and Zhang, Yanyong},
  booktitle={2024 IEEE International Conference on Robotics and Automation (ICRA)},
  pages={17961--17967},
  year={2024},
  organization={IEEE}
}
```
