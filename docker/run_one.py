"""Run the authors' run.py unchanged; also record the pose before run.py sets z to 0.

VARIANT_PINDEX=paper    Voxel PFilter with the formula in Sec. IV-D of the paper: f / (t - t0) > 0.5
VARIANT_START=search    tries start motions of 0, 1, ..., 10 m forward and takes the best coarse registration
"""
import os
import runpy
import sys

import numpy as np
import open3d as o3d

sys.path.insert(0, os.getcwd())
import OCC_VO as module  # noqa: E402

Base = module.OCC_VO
PINDEX = os.environ.get("VARIANT_PINDEX", "")
START = os.environ.get("VARIANT_START", "")
RAW = os.environ["RAW_POSES"]


class Recorder(Base):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.poses = []
        self.record()

    def record(self):
        self.poses.append(np.array(self.pose)[:3].ravel())
        np.savetxt(RAW, self.poses)

    def pfilter(self, pcd, presentation):
        if PINDEX != "paper":
            return super().pfilter(pcd, presentation)
        seen, age = pcd[:, 5] + 1, pcd[:, 4] - 1  # the code starts with observe = 0 and round = 1
        return pcd[seen > 0.5 * age]

    def search_start(self, target):
        """First motion without ground truth: highest fitness of the coarse registration, then lowest RMSE."""
        reg = o3d.pipelines.registration
        source, _ = self.convert_o3d(self.pcd)
        source.estimate_normals()
        moved, _ = self.convert_o3d(self.init_map(target))
        moved.estimate_normals()
        best = None
        for metres in range(11):
            start = np.eye(4)
            start[0, 3] = metres
            result = reg.registration_generalized_icp(
                moved, source, 1, start, reg.TransformationEstimationForGeneralizedICP(0.001))
            print(f"start {metres} m: fitness {result.fitness:.4f}, inlier RMSE {result.inlier_rmse:.4f}, "
                  f"x {result.transformation[0, 3]:.2f} m")
            key = (result.fitness, -result.inlier_rmse)
            if best is None or key > best[0]:
                best = (key, start)
        return best[1]

    def registration_icp(self, target, *args, **kwargs):
        if START == "search" and len(self.poses) == 1:
            self.trans = self.search_start(target)
        super().registration_icp(target, *args, **kwargs)
        self.record()


module.OCC_VO = Recorder
sys.argv = ["run.py"] + sys.argv[1:]
runpy.run_path("run.py", run_name="__main__")
