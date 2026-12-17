"""RobustCap IMU-only as the Kalman filter's prior (``settings.kf_prior = "robustcap"``).

RobustCap runs in its own Python environment (Python 3.11, its own torch), in a
child process (:mod:`rtcosmik.kf.robustcap_server`), one frame per request.
This module talks to it and changes frames:

* in: the six IMUs as SMPL segment orientations and free accelerations in
  RT-COSMIK's world (Z-up), in RobustCap's order;
* RobustCap works in a camera frame: a virtual camera looking horizontally
  along the world's Y axis, its y axis pointing down (gravity), as a camera of
  its training data;
* out: the 24 global SMPL rotations and the regressed root velocity, back in
  the world.

RobustCap is not part of this repository (MIT license, github.com/shaohua-pan/RobustCap);
``settings.rc_dir`` points to its installation (src/, venv/, work/ with
models/SMPL_male.pkl and data/weights/sig_mp/best_weights.pt), ``settings.rc_python``
to its Python 3.11.
"""
import logging
import os
import pickle
import subprocess
from pathlib import Path

import numpy as np

LOGGER = logging.getLogger(__name__)

#: RobustCap's IMU order, as SMPL joints: L_LowArm, R_LowArm, L_LowLeg, R_LowLeg, Head, Pelvis.
RC_SMPL = (18, 19, 4, 5, 15, 0)
#: World (Z-up) -> RobustCap's virtual camera: x = X, y = -Z (down), z = Y.
R_CW = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
GRAVITY_WORLD = np.array([0.0, 0.0, -1.0])


class RobustCapClient:
    def __init__(self, settings, logger=None):
        self.logger = logger or LOGGER
        server = Path(__file__).with_name("robustcap_server.py")
        env = dict(os.environ)
        if settings.rc_device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        env.pop("PYTHONPATH", None)          # RT-COSMIK's Python 3.10 packages must not shadow RobustCap's
        self.proc = subprocess.Popen([settings.rc_python, "-s", str(server), settings.rc_dir],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        hello = pickle.load(self.proc.stdout)
        self.logger.info("[KF] RobustCap IMU-only running (%s), from %s", hello.get("device"), settings.rc_dir)
        self.first = True
        self.ms = float("nan")

    def step(self, ori_w, acc_w):
        """ori_w (6,3,3) SMPL segment orientations, acc_w (6,3) free accelerations (m/s^2), world, RobustCap's
        order -> (glob (24,3,3) global SMPL rotations, vreg (3,) root velocity m/s, contact (2,)), world."""
        req = {"ori": np.einsum("ab,tbc->tac", R_CW, ori_w), "acc": acc_w @ R_CW.T,
               "gravity": R_CW @ GRAVITY_WORLD, "first": self.first}
        pickle.dump(req, self.proc.stdin); self.proc.stdin.flush()
        rep = pickle.load(self.proc.stdout)
        self.first = False
        self.ms = rep["ms"]
        return np.einsum("ba,tbc->tac", R_CW, rep["glob"]), R_CW.T @ rep["vreg"], rep["contact"]

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
