"""IMU calibration, as on the imu-branch live pipeline.

Each IMU ``idx`` of ``settings.imu_active_indices`` is mounted on the segment
``settings.imu_segments[idx]`` (a pinocchio frame name). Its orientation in the
world is

    R_world_seg = cw_R_ne @ ne_R_imu @ R_seg_imu^T

with ``ne_R_imu`` the sensor's Euler angles ('ZYX' extrinsic, yaw-pitch-roll,
degrees), and the two calibration rotations read from
``settings.imu_calib_dir`` (``imu_world_calib_imu<idx>.yaml``: ``w_R_N``;
``imu_seg_calib_imu<idx>.yaml``: ``R_seg_imu``).

Online calibration (imu-branch ``PipelineProcess._online_mhe_calib``): during a
window of ``calib_n`` frames the pairs (R_imu, get_<seg>_pose(markers)) are
collected, the markers being NLF + IIR, and

    R_seg ~ A R_imu B   ->   cw_R_ne = A,   R_seg_imu = B^T

is solved by :func:`solve_ab` (alternating A / B, yaw grid start, two outlier
rounds), starting from the yaml B and this run's heading. The result replaces
the yaml one if its median residual on these frames is lower, and with
``settings.imu_calib_save`` is written back to the yaml files (the old ones
kept as ``*.bak_<time>``).

:func:`autocal`, :func:`solve_ab` and :func:`rot_residual_deg` are the
functions of imu_autocal.py / posenet_online.py the imu-branch imports,
copied here unchanged.
"""
import logging
import os
import shutil
from datetime import datetime

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

from rtcosmik.human_model import model_utils

LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# imu_autocal.py / posenet_online.py (unchanged)
# ---------------------------------------------------------------------------

def rot_mean(Ms):
    """Chordal L2 mean of rotations (n, 3, 3): projection of their sum onto SO(3)."""
    U, _, Vt = np.linalg.svd(Ms.sum(0))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def yaw_mean(Ms):
    """Closest rotation about Z to the sum of (n, 3, 3)."""
    M = Ms.sum(0)
    th = np.arctan2(M[1, 0] - M[0, 1], M[0, 0] + M[1, 1])
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rz(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def autocal(R_raw, R_ref, yaw_only=True, iters=20, n_grid=72, init=None):
    """R_raw, R_ref (n, 3, 3) on frames where both exist -> A, B with R_ref ~ A R_raw B.
    Starts from the best yaw on a grid (for a fixed A the best B is closed form), or from init=(A0, B0)."""
    if init is not None:
        A0, B = init
        A0 = np.asarray(A0, float)
        B = np.asarray(B, float)
        A = yaw_mean(A0[None]) if yaw_only else A0
        B = rot_mean(np.einsum("tba,cb,tcd->tad", R_raw, A, R_ref))
    else:
        best = None
        for th in np.linspace(-np.pi, np.pi, n_grid, endpoint=False):
            A = rz(th)
            B = rot_mean(np.einsum("tba,cb,tcd->tad", R_raw, A, R_ref))
            fit = np.einsum("ab,tbc,cd,tad->", A, R_raw, B, R_ref)
            if best is None or fit > best[0]:
                best = (fit, B)
        B = best[1]
    for _ in range(iters):
        X = np.einsum("tab,cb,tdc->tad", R_ref, B, R_raw)
        A = yaw_mean(X) if yaw_only else rot_mean(X)
        B = rot_mean(np.einsum("tba,cb,tcd->tad", R_raw, A, R_ref))
    return A, B


def rot_residual_deg(A, B, Rr, Rf):
    """Per-frame angle (deg) between A R_raw B and the reference."""
    fit = np.einsum("ab,tbc,cd->tad", A, Rr, B)
    c = (np.einsum("tba,tbc->tac", fit, Rf).trace(axis1=1, axis2=2) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def solve_ab(Rr, Rf, warm, yaw_only, use_grid=True):
    """A, B with Rf ~ A Rr B: from the warm start (or None) and from the yaw grid, the lower median residual
    wins, then two robust refits without the frames whose reference is badly off. Returns A, B, residuals (deg),
    median residual before the refits, the kept mask and whether the grid start won."""
    A, B = autocal(Rr, Rf, yaw_only=yaw_only, init=warm)
    res = rot_residual_deg(A, B, Rr, Rf)
    grid = False
    if warm is not None and use_grid:
        A2, B2 = autocal(Rr, Rf, yaw_only=yaw_only)
        res2 = rot_residual_deg(A2, B2, Rr, Rf)
        if np.median(res2) < np.median(res):
            A, B, res, grid = A2, B2, res2, True
    res_all = float(np.median(res))
    keep = np.ones(len(res), bool)
    for _ in range(2):
        keep = res <= max(2.0 * np.median(res), 8.0)
        if keep.sum() < 0.3 * len(res):
            break
        A, B = autocal(Rr[keep], Rf[keep], yaw_only=yaw_only, init=(A, B))
        res = rot_residual_deg(A, B, Rr, Rf)
    return A, B, res, res_all, keep, grid


# ---------------------------------------------------------------------------
# imu-branch PipelineProcess IMU code
# ---------------------------------------------------------------------------

#: IMU segment (pinocchio frame name) -> model_utils.get_<name>_pose, where the names differ.
POSE_ALIAS = {"middle_pelvis": "pelvis"}


def euler_to_R(angle_deg):
    """The sensor's (roll, pitch, yaw) in degrees -> ne_R_imu, 'ZYX' extrinsic as calibrate_imu_world_frame.py."""
    roll, pitch, yaw = angle_deg
    return R.from_euler('ZYX', [yaw, pitch, roll], degrees=True).as_matrix()


def marker_segment_frame(seg, mks_dict):
    """Segment frame built from the markers (model_utils.get_<seg>_pose), or None if a marker is missing."""
    try:
        Rm = np.asarray(getattr(model_utils, f"get_{POSE_ALIAS.get(seg, seg)}_pose")(mks_dict))[:3, :3]
    except (KeyError, ValueError):
        return None
    return Rm if np.isfinite(Rm).all() else None


class IMUCalibration:
    """The active IMUs' calibration: loaded from the yaml files, refined online.

    Args:
        settings: the settings (imu_active_indices, imu_segments, imu_calib_dir,
            imu_calib_save, imu_full_rot).
        calib_n: frames of the online calibration window.
    """

    def __init__(self, settings, calib_n, logger=None):
        self.settings, self.calib_n = settings, int(calib_n)
        self.logger = logger or LOGGER
        self.calib = []          # [(idx, segment, R_seg_imu, cw_R_ne)]
        self._pairs, self._prev, self.done = {}, {}, set()
        self._stamp = None
        self.no_yaml = set()     # IMUs without calibration files: calibrated online only
        self.failed = set()      # of those, the ones the window could not calibrate: not used
        self._load()
        self.segs = {idx: seg for idx, seg, _, _ in self.calib
                     if hasattr(model_utils, f"get_{POSE_ALIAS.get(seg, seg)}_pose")}

    def _load(self):
        d = self.settings.imu_calib_dir
        for idx in self.settings.imu_active_indices:
            seg = self.settings.imu_segments[idx]
            world_path = os.path.join(d, f"imu_world_calib_imu{idx}.yaml")
            seg_path = os.path.join(d, f"imu_seg_calib_imu{idx}.yaml")
            if not os.path.exists(world_path) or not os.path.exists(seg_path):
                # No yaml yet (a new sensor, e.g. the head's): the online calibration starts from the yaw grid.
                self.logger.warning("[IMU] %d -> '%s': no calibration files in %s, calibrated online only",
                                    idx, seg, d)
                self.calib.append((idx, seg, np.eye(3), np.eye(3)))
                self.no_yaml.add(idx)
                continue
            with open(world_path) as handle:
                cw_R_ne = np.array(yaml.safe_load(handle)['w_R_N']['data']).reshape(3, 3)
            with open(seg_path) as handle:
                doc = yaml.safe_load(handle)
            R_seg_imu = np.array(doc['R_seg_imu']['data']).reshape(3, 3)
            if doc.get('segment') != seg:
                self.logger.warning("[IMU] %d: R_seg_imu calibrated against '%s', applied at '%s'.",
                                    idx, doc.get('segment'), seg)
            self.calib.append((idx, seg, R_seg_imu, cw_R_ne))
            self.logger.info("[IMU] %d -> '%s'", idx, seg)

    @property
    def calibrating(self):
        return any(idx not in self.done for idx in self.segs)

    def world_rotations(self, raw):
        """{idx: (R_world_seg (3,3), acc in the segment frame (3,))} for the IMUs in ``raw``."""
        out = {}
        for idx, _seg, R_seg_imu, cw_R_ne in self.calib:
            d = raw.get(idx)
            if d is None or idx in self.failed:
                continue
            out[idx] = (cw_R_ne @ euler_to_R(d['angle']) @ R_seg_imu.T,
                        R_seg_imu @ np.asarray(d['acc'], float))
        return out

    def add(self, raw, mks_dict):
        """One frame of the online calibration window (imu-branch _online_mhe_calib)."""
        if raw is None or mks_dict is None:
            return
        for idx in [i for i in self.segs if i not in self.done]:
            seg = self.segs[idx]
            Rr, Rs = self._pairs.setdefault(idx, ([], []))
            d = raw.get(idx)
            key = None if d is None else tuple(np.round(np.r_[d['angle'], d['gyro'], d['acc']], 6))
            stale = key is None or self._prev.get(idx) == key or not np.any(key)
            self._prev[idx] = key
            Rm = marker_segment_frame(seg, mks_dict)
            if stale or Rm is None:
                continue
            Rr.append(euler_to_R(d['angle']))
            Rs.append(Rm)
            if len(Rs) >= self.calib_n:
                self._solve(idx)

    def _solve(self, idx):
        self.done.add(idx)
        Rr, Rs = (np.stack(x) for x in self._pairs.pop(idx))
        i = next(k for k, c in enumerate(self.calib) if c[0] == idx)
        _, seg, old_seg, _old_w = self.calib[i]
        A0 = yaw_mean(np.einsum("tab,cb,tdc->tad", Rs, old_seg.T, Rr))     # this run's heading, from the yaml B
        full_rot = bool(getattr(self.settings, 'imu_full_rot', False))
        A, B, res, _, keep, grid = solve_ab(Rr, Rs, (A0, old_seg.T), not full_rot, use_grid=True)
        res_yaml = rot_residual_deg(A0, old_seg.T, Rr, Rs)
        msg = "median residual %.1f deg (%d/%d frames kept, start: %s) vs yaml %.1f deg"
        args = (float(np.median(res)), int(keep.sum()), len(res), "5-deg yaw grid" if grid else "yaml",
                float(np.median(res_yaml)))
        if idx not in self.no_yaml and np.median(res) >= np.median(res_yaml):
            self.logger.info("[IMU] %d '%s': online calibration NOT applied, the yaml fits better: " + msg,
                             idx, seg, *args)
            return
        self.calib[i] = (idx, seg, B.T, A)
        self.logger.info("[IMU] %d '%s': calibration updated online: " + msg, idx, seg, *args)
        if getattr(self.settings, 'imu_calib_save', False):
            self._save(idx, seg, B.T, A, float(np.median(res)), int(keep.sum()))

    def finish(self):
        """End the window: solve the IMUs that collected fewer than calib_n frames but at least a third."""
        for idx in [i for i in self.segs if i not in self.done]:
            n = len(self._pairs.get(idx, ([], []))[1])
            if n >= self.calib_n // 3:
                self._solve(idx)
            else:
                self.done.add(idx)
                if idx in self.no_yaml:
                    self.failed.add(idx)
                self.logger.warning("[IMU] %d: only %d frames in the calibration window, %s", idx, n,
                                    "NOT calibrated" if idx in self.no_yaml else "yaml calibration kept")

    def _save(self, idx, seg, R_seg_imu, cw_R_ne, med_res, n_kept):
        """Write an applied online calibration back to imu_calib_dir, the old files kept as *.bak_<run start>."""
        d = self.settings.imu_calib_dir
        self._stamp = self._stamp or datetime.now().strftime('%Y%m%d_%H%M%S')
        src = f"online IMU calibration {self._stamp}: median residual {med_res:.1f} deg on {n_kept} frames"
        for name, key, M in ((f"imu_seg_calib_imu{idx}.yaml", 'R_seg_imu', R_seg_imu),
                             (f"imu_world_calib_imu{idx}.yaml", 'w_R_N', cw_R_ne)):
            path = os.path.join(d, name)
            try:
                doc = {}
                if os.path.exists(path):
                    shutil.copy2(path, f"{path}.bak_{self._stamp}")
                    with open(path) as f:
                        doc = yaml.safe_load(f) or {}
                doc.update({'imu_index': idx, key: {'rows': 3, 'cols': 3, 'dt': 'd',
                                                    'data': np.asarray(M, float).flatten().tolist()},
                            'source': src})
                doc['num_samples'] = n_kept
                if key == 'R_seg_imu':
                    doc.update(segment=seg, rmse=med_res)
                with open(path, 'w') as f:
                    yaml.safe_dump(doc, f)
            except Exception as e:     # never stop the run for a file write
                self.logger.warning("[IMU] %d: could not write %s: %s", idx, path, e)
                continue
        self.logger.info("[IMU] %d '%s': online calibration saved to %s (old files kept as *.bak_%s)",
                         idx, seg, d, self._stamp)
