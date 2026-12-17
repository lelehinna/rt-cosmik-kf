"""The IMU + NLF Kalman filter in the live pipeline (``settings.kf_enabled``).

:class:`KFOnline` runs the two filters of the offline fusion frame by frame:
the joint filter (:class:`~rtcosmik.kf.joint_filter.JointKF`, 16 SMPL segment
orientations) and the pelvis filter
(:class:`~rtcosmik.kf.pelvis_filter.PelvisPosFilter`, root position and
velocity), and gives the 43 landmarks of its state to the inverse kinematics
in place of the IIR-filtered ones.

It starts with a calibration window of ``settings.kf_calib_s`` seconds of
tracked frames, during which the pipeline runs as without it (NLF -> IIR -> IK)
and :class:`KFOnline` collects:

* every frame: the IMU readings and the IIR-filtered landmarks, for the IMU
  calibration (:class:`~rtcosmik.sensor.calibration.IMUCalibration`, the same
  as the imu-branch);
* every ``settings.kf_smpl_every`` frames: NLF's SMPL fit of the best view
  (global segment rotations and joints, in the world), with the fused landmarks
  and the IMU readings of that frame.

At the end of the window: the IMUs are calibrated against the segment frames
of the landmarks; each IMU's constant rotation from that segment frame to the
SMPL segment frame is fitted on the SMPL frames; the body (bone vectors,
landmark offsets, the pelvis landmarks in the pelvis frame) is fitted as in the
offline fusion (:func:`~rtcosmik.kf.kin.fit_body`); and the two filters start
from the last SMPL frame.

Per frame, after the window (run_fusion.py's order, mode "nlf"):
  1 pelvis predict with the pelvis IMU's specific force (or constant velocity
    without it), R_p and its covariance from the joint filter;
  2 joint filter: predict, IMU orientation updates (``kf_imu_sigma_deg``),
    NLF landmark update with the root position and covariance of the pelvis filter;
  3 pelvis NLF update on the 4 pelvis landmarks, R_p fixed.
A frame where nobody is seen runs the predicts and the IMU updates only.
"""
import logging
import time

import numpy as np

from rtcosmik.kf import kin
from rtcosmik.kf.joint_filter import JointKF
from rtcosmik.kf.pelvis_filter import PelvisPosFilter

LOGGER = logging.getLogger(__name__)

#: IMU segment (pinocchio frame) -> the SMPL joint whose segment it is mounted on.
IMU_TO_SMPL = {"left_lowerleg": 4, "right_lowerleg": 5, "middle_head": 15,
               "left_lowerarm": 18, "right_lowerarm": 19, "middle_pelvis": 0}
#: The pelvis landmarks, used by the pelvis filter.
PELVIS = ("RASI", "LASI", "RPSI", "LPSI")
#: An IMU reading older than this is a dropout, not a reading.
IMU_MAX_AGE = 0.2   # s


def _proj_so3(M):
    U, _, Vt = np.linalg.svd(M)
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def _angle_deg(Ra, Rb):
    c = (np.einsum('...ba,...bc->...ac', Ra, Rb).trace(axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def fused_sigma(views, used, n_markers):
    """Per-landmark NLF sigma of the fused views, inverse-variance combined as the
    fusion weights them (NaN where no used view reported one)."""
    unc = getattr(views, 'uncertainties', None)
    if unc is None or not used:
        return np.full(n_markers, np.nan)
    s = np.asarray(unc, float)[list(used), :n_markers]
    w = np.where(np.isfinite(s), 1.0 / np.maximum(s, 1e-6) ** 2, 0.0).sum(0)
    return np.where(w > 0, 1.0 / np.sqrt(np.maximum(w, 1e-12)), np.nan)


class KFOnline:
    """See the module.

    Args:
        settings: the settings (kf_*, imu_*, marker_names, fs).
        imu_calibration: an :class:`~rtcosmik.sensor.calibration.IMUCalibration`,
            or None to run without IMUs (the filters then predict at constant
            velocity and take NLF only).
    """

    def __init__(self, settings, imu_calibration=None, logger=None):
        self.settings = settings
        self.logger = logger or LOGGER
        self.names = list(settings.marker_names)
        self.pel = [self.names.index(n) for n in PELVIS]
        self.imu = imu_calibration
        self.calib_n = max(1, round(settings.kf_calib_s * settings.fs))
        self.sig_imu2 = np.radians(settings.kf_imu_sigma_deg) ** 2
        self.reset()

    def reset(self):
        """Start again from the calibration window (a new person)."""
        self.ready = False
        self.jk = self.pf = None
        self._frames = 0
        self._samples = []        # (G24, J24, X, raw_imu)
        self._C = {}              # imu idx -> (smpl joint, C: R_smpl = R_world_seg C)
        self._t_last = None

    # ------------------------------------------------------------------
    # calibration window
    # ------------------------------------------------------------------

    def wants_smpl(self):
        """Whether this window frame should give an SMPL sample."""
        return not self.ready and self._frames % max(1, int(self.settings.kf_smpl_every)) == 0

    def collect(self, mks_dict, raw_imu, smpl=None, fused=None):
        """One tracked frame of the window. ``smpl`` = (G (24,3,3), J (24,3)) in the
        world, with ``fused`` (M,3) the fused landmarks of the same frame; or None.
        Returns True once the filters have started."""
        self._frames += 1
        if self.imu is not None:
            self.imu.add(raw_imu, mks_dict)
        if smpl is not None and fused is not None and np.isfinite(smpl[0]).all():
            self._samples.append((smpl[0], smpl[1], np.asarray(fused, float), raw_imu))
        if self._frames >= self.calib_n and smpl is not None and len(self._samples) >= 10:
            self._start()
        return self.ready

    def _start(self):
        G = np.stack([s[0] for s in self._samples]); J = np.stack([s[1] for s in self._samples])
        X = np.stack([s[2] for s in self._samples])
        if self.imu is not None:
            self.imu.finish()
            self._align_imus()
        mask = np.isfinite(X).all((1, 2)) & np.isfinite(J).all((1, 2))
        force = {k: 0 for k in self.pel}
        bone, seg_of, offs, spread = kin.fit_body(G, J, X, mask, force=force)
        c = np.stack([np.einsum('tba,tb->ta', G[mask, 0], X[mask, m] - J[mask, 0]).mean(0) for m in self.pel])
        self.jk = JointKF(G[-1][kin.SEG].copy(), bone, seg_of, offs)
        self.pf = PelvisPosFilter(J[-1, 0], c, sigma_acc=self.settings.kf_acc_sigma)
        self.ready = True
        self._t_last = None
        self.logger.info("[KF] started after %d frames (%d SMPL samples): landmark spread median %.1f mm, "
                         "max %.1f mm (%s)", self._frames, len(self._samples), 1e3 * np.median(spread),
                         1e3 * spread.max(), self.names[int(np.argmax(spread))])
        self._samples = []

    def _align_imus(self):
        """Per IMU, the constant C with R_smpl_seg ~ R_world_seg(IMU) C, on the SMPL samples."""
        for idx, seg, _, _ in self.imu.calib:
            j = IMU_TO_SMPL.get(seg)
            if j is None:
                continue
            Ri, Rs = [], []
            for G, _, _, raw in self._samples:
                r = self._fresh(raw).get(idx)
                if r is not None and np.isfinite(G[j]).all():
                    Ri.append(r[0]); Rs.append(G[j])
            if len(Ri) < 5:
                self.logger.warning("[KF] IMU %d '%s': %d SMPL frames with a reading, not used", idx, seg, len(Ri))
                continue
            Ri, Rs = np.stack(Ri), np.stack(Rs)
            C = _proj_so3(np.einsum('tba,tbc->ac', Ri, Rs))
            res = _angle_deg(Ri @ C, Rs)
            self._C[idx] = (j, C)
            self.logger.info("[KF] IMU %d '%s' -> SMPL segment %d: median residual %.1f deg on %d frames",
                             idx, seg, j, float(np.median(res)), len(res))

    def _fresh(self, raw):
        """The IMU readings of ``raw`` not older than IMU_MAX_AGE, calibrated: {idx: (R_world_seg, acc_seg)}."""
        if self.imu is None or not raw:
            return {}
        now = time.time()
        ok = {i: d for i, d in raw.items()
              if np.any(d['angle']) and now - d.get('t', now) <= IMU_MAX_AGE}
        return self.imu.world_rotations(ok)

    # ------------------------------------------------------------------
    # filtering
    # ------------------------------------------------------------------

    def step(self, X, sigma, raw_imu):
        """One frame after the window: the filters' landmarks (M, 3) in the world.
        ``X`` (M,3) fused NLF landmarks (NaN rows for unseen ones) with their
        ``sigma`` (M,), or None when nobody was seen."""
        t = time.perf_counter()
        dt = self.settings.dt if self._t_last is None else t - self._t_last
        dt = float(np.clip(dt, 0.2 * self.settings.dt, 5 * self.settings.dt))
        self._t_last = t
        imu = {idx: (R @ self._C[idx][1], a) for idx, (R, a) in self._fresh(raw_imu).items() if idx in self._C}
        jk, pf = self.jk, self.pf
        # 1 pelvis predict, R_p of the previous frame
        pel = next((idx for idx, (j, _) in self._C.items() if j == 0 and idx in imu), None)
        a = None if pel is None else self._C[pel][1].T @ imu[pel][1]      # pelvis frame -> SMPL pelvis frame
        pf.predict(jk.G[0], a, jk.pelvis_rot_cov_world(), dt)
        # 2 joint filter
        jk.predict(dt)
        for idx, (R, _) in imu.items():
            jk.update_rot(self._C[idx][0], R, self.sig_imu2 * np.eye(3))
        if X is not None:
            jk.update_markers(X, sigma, pf.p, pf.pos_cov())
            # 3 pelvis NLF update, R_p fixed
            pf.update_nlf(X[self.pel], sigma[self.pel], jk.G[0])
        return jk.markers(pf.p)
