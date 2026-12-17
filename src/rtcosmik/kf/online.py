"""The IMU + NLF Kalman filter in the live pipeline (``settings.kf_enabled``).

:class:`KFOnline` runs the two filters of the offline fusion frame by frame:
the joint filter (:class:`~rtcosmik.kf.joint_filter.JointKF`, 16 SMPL segment
orientations) and the pelvis filter (root position), and is updated with
the IIR-filtered NLF landmarks; the 43 landmarks of its state go to the inverse
kinematics.

``settings.kf_prior`` chooses what the filters are driven by:

* ``"robustcap"`` (the offline study's best configuration, v10 C):
  RobustCap IMU-only (:mod:`rtcosmik.kf.robustcap`) on the six IMUs gives every
  segment's orientation (aligned per segment to NLF's SMPL frames,
  ``kf_rot_sigma_deg``) and the root velocity the pelvis filter predicts with
  (:class:`~rtcosmik.kf.pelvis_filter.PelvisVelFilter`, ``kf_vel_sigma``);
* ``"none"``: no learned prior. The IMU segments take their calibrated IMU
  orientation (``kf_imu_sigma_deg``), the others follow the landmarks, and the
  pelvis filter predicts with the pelvis IMU's acceleration
  (:class:`~rtcosmik.kf.pelvis_filter.PelvisPosFilter`).

A session starts with calibration, during which the pipeline runs as without
the filter (NLF -> IIR -> IK):

1. ``kf_calib_s`` seconds of tracked frames: every frame, the IMU readings and
   the IIR-filtered landmarks, for the IMU calibration
   (:class:`~rtcosmik.sensor.calibration.IMUCalibration`, the imu-branch's);
   every ``kf_smpl_every`` frames, NLF's SMPL fit of the best view (global
   segment rotations and joints, world) with the fused landmarks and the IMU
   readings. At its end the IMUs are calibrated, and each IMU's constant
   rotation to its SMPL segment frame is fitted on the SMPL frames.
2. ``"robustcap"`` only, ``kf_rc_align_s`` more seconds: RobustCap runs on the
   calibrated IMUs, and each segment's constant rotation from RobustCap's frame
   to NLF's SMPL frame is fitted on the SMPL frames (run_fusion.py --rot-align).

Then the body (bone vectors, landmark offsets, the pelvis landmarks in the
pelvis frame) is fitted on all the SMPL frames (:func:`~rtcosmik.kf.kin.fit_body`),
and the filters start from the last one.

Per frame after that (run_fusion.py's order, mode "nlf"): 1 pelvis predict;
2 joint filter predict, rotation updates, NLF landmark update with the root
position and covariance of the pelvis filter; 3 pelvis NLF update on the four
pelvis landmarks, R_p fixed. A frame where nobody is seen, or where the pelvis
is at the image border in every view (``vis_bad``, run_fusion.py --vis-gate 0
--vis-no-box), runs the predicts and the rotation updates only.
"""
import logging
import time

import numpy as np

from rtcosmik.kf import kin
from rtcosmik.kf.joint_filter import JointKF
from rtcosmik.kf.pelvis_filter import PelvisPosFilter, PelvisVelFilter

LOGGER = logging.getLogger(__name__)

#: IMU segment (pinocchio frame) -> the SMPL joint whose segment it is mounted on.
IMU_TO_SMPL = {"left_lowerleg": 4, "right_lowerleg": 5, "middle_head": 15,
               "left_lowerarm": 18, "right_lowerarm": 19, "middle_pelvis": 0}
#: The pelvis landmarks, used by the pelvis filter.
PELVIS = ("RASI", "LASI", "RPSI", "LPSI")
#: An IMU reading older than this is a dropout, not a reading.
IMU_MAX_AGE = 0.2   # s
G = 9.81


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


def pelvis_out_of_view(views, used, pelvis, width, height):
    """run_fusion.py's visibility gate (margin 0, no box rule), per view: a pelvis
    landmark's 2D projection outside the image. True when it holds in every used view."""
    if not used:
        return False
    for c in used:
        k = views.keypoints[c]
        if k is None:
            return False
        k = np.asarray(k, float)[list(pelvis)]
        if not ((k[:, 0] < 0) | (k[:, 0] > width) | (k[:, 1] < 0) | (k[:, 1] > height)).any():
            return False
    return True


class KFOnline:
    """See the module.

    Args:
        settings: the settings (kf_*, rc_*, imu_*, marker_names, fs).
        imu_calibration: an :class:`~rtcosmik.sensor.calibration.IMUCalibration`,
            or None to run without IMUs (no prior; the filters then predict at
            constant velocity and take NLF only).
    """

    def __init__(self, settings, imu_calibration=None, logger=None):
        self.settings = settings
        self.logger = logger or LOGGER
        self.names = list(settings.marker_names)
        self.pel = [self.names.index(n) for n in PELVIS]
        self.imu = imu_calibration
        self.calib_n = max(1, round(settings.kf_calib_s * settings.fs))
        self.align_n = max(1, round(settings.kf_rc_align_s * settings.fs))
        self.sig_imu2 = np.radians(settings.kf_imu_sigma_deg) ** 2
        self.sig_rot2 = np.radians(settings.kf_rot_sigma_deg) ** 2
        self.rc = None
        self.reset()

    def reset(self):
        """Start again from the calibration (a new person)."""
        self.close()
        self.ready = False
        self.phase = "calib"
        self.prior = self.settings.kf_prior if self.imu is not None else "none"
        self.jk = self.pf = None
        self._frames = 0
        self._samples = []        # (G24, J24, X, raw_imu)
        self._C = {}              # imu idx -> (smpl joint, C: R_smpl = R_world_seg C)
        self._rc_pairs = []       # (RobustCap glob (24,3,3), NLF SMPL G (24,3,3))
        self._rc_C = None         # (24,3,3): NLF SMPL frame = RobustCap frame C, per segment
        self._rc_last = {}        # smpl joint -> (R, free acc) last reading, for a dropout
        self._rc_out = None
        self._t_last = None

    def close(self):
        if self.rc is not None:
            self.rc.close()
            self.rc = None

    # ------------------------------------------------------------------
    # calibration
    # ------------------------------------------------------------------

    def wants_smpl(self):
        """Whether this calibration frame should give an SMPL sample."""
        return not self.ready and self._frames % max(1, int(self.settings.kf_smpl_every)) == 0

    def collect(self, mks_dict, raw_imu, smpl=None, fused=None):
        """One tracked frame of the calibration. ``smpl`` = (G (24,3,3), J (24,3)) in
        the world, with ``fused`` (M,3) the fused landmarks of the same frame; or
        None. Returns True once the filters have started."""
        self._frames += 1
        if smpl is not None and (fused is None or not np.isfinite(smpl[0]).all()):
            smpl = None
        if smpl is not None:
            self._samples.append((smpl[0], smpl[1], np.asarray(fused, float), raw_imu))
        if self.phase == "calib":
            if self.imu is not None:
                self.imu.add(raw_imu, mks_dict)
            if self._frames >= self.calib_n and smpl is not None and len(self._samples) >= 10:
                if self.imu is not None:
                    self.imu.finish()
                    self._align_imus()
                if self.prior == "robustcap" and self._start_robustcap():
                    self.phase, self._align_from = "align", self._frames
                else:
                    self._start()
        elif self.phase == "align":
            glob, _, _ = self._rc_step(raw_imu)
            if smpl is not None:
                self._rc_pairs.append((glob, smpl[0]))
            if self._frames - self._align_from >= self.align_n and smpl is not None and len(self._rc_pairs) >= 10:
                self._fit_rc_alignment()
                self._start()
        return self.ready

    def _start(self):
        Gs = np.stack([s[0] for s in self._samples]); J = np.stack([s[1] for s in self._samples])
        X = np.stack([s[2] for s in self._samples])
        mask = np.isfinite(X[:, self.pel]).all((1, 2)) & np.isfinite(J).all((1, 2))
        force = {k: 0 for k in self.pel}
        bone, seg_of, offs, spread = kin.fit_body(Gs, J, X, mask, force=force)
        c = np.stack([np.einsum('tba,tb->ta', Gs[mask, 0], X[mask, m] - J[mask, 0]).mean(0) for m in self.pel])
        self.jk = JointKF(Gs[-1][kin.SEG].copy(), bone, seg_of, offs)
        if self.prior == "robustcap":
            self.pf = PelvisVelFilter(J[-1, 0], c, self.settings.kf_vel_sigma)
        else:
            self.pf = PelvisPosFilter(J[-1, 0], c, sigma_acc=self.settings.kf_acc_sigma)
        self.ready, self.phase = True, "run"
        self._t_last = None
        self.logger.info("[KF] started after %d frames (%d SMPL samples, prior: %s): landmark spread median "
                         "%.1f mm, max %.1f mm (%s)", self._frames, len(self._samples), self.prior,
                         1e3 * np.median(spread), 1e3 * spread.max(), self.names[int(np.argmax(spread))])
        self._samples, self._rc_pairs = [], []

    def _align_imus(self):
        """Per IMU, the constant C with R_smpl_seg ~ R_world_seg(IMU) C, on the SMPL samples."""
        for idx, seg, _, _ in self.imu.calib:
            j = IMU_TO_SMPL.get(seg)
            if j is None:
                continue
            Ri, Rs = [], []
            for Gs, _, _, raw in self._samples:
                r = self._fresh(raw).get(idx)
                if r is not None and np.isfinite(Gs[j]).all():
                    Ri.append(r[0]); Rs.append(Gs[j])
            if len(Ri) < 5:
                self.logger.warning("[KF] IMU %d '%s': %d SMPL frames with a reading, not used", idx, seg, len(Ri))
                continue
            Ri, Rs = np.stack(Ri), np.stack(Rs)
            C = _proj_so3(np.einsum('tba,tbc->ac', Ri, Rs))
            res = _angle_deg(Ri @ C, Rs)
            self._C[idx] = (j, C)
            self.logger.info("[KF] IMU %d '%s' -> SMPL segment %d: median residual %.1f deg on %d frames",
                             idx, seg, j, float(np.median(res)), len(res))

    def _start_robustcap(self):
        """Start RobustCap; False (no prior then) when an IMU it needs is not calibrated, or it cannot start."""
        from rtcosmik.kf.robustcap import RC_SMPL, RobustCapClient
        have = {j for j, _ in self._C.values()}
        missing = [j for j in RC_SMPL if j not in have]
        if missing:
            self.logger.warning("[KF] RobustCap needs an IMU on SMPL segments %s, which have none calibrated "
                                "(imu_active_indices, imu_segments): running without a prior", missing)
            self.prior = "none"
            return False
        try:
            self.rc = RobustCapClient(self.settings, logger=self.logger)
        except Exception as e:
            self.logger.warning("[KF] RobustCap did not start (%s): running without a prior", e)
            self.prior = "none"
            return False
        return True

    def _rc_step(self, raw_imu):
        """RobustCap on this frame's calibrated IMUs (a dropped-out one holds its last reading), world."""
        from rtcosmik.kf.robustcap import RC_SMPL
        for idx, (R, a) in self._fresh(raw_imu).items():
            if idx in self._C:
                j, C = self._C[idx]
                self._rc_last[j] = (R @ C, R @ a - np.array([0.0, 0.0, G]))   # free acceleration, world
        if any(j not in self._rc_last for j in RC_SMPL):
            return np.full((24, 3, 3), np.nan), np.zeros(3), np.zeros(2)
        ori = np.stack([self._rc_last[j][0] for j in RC_SMPL])
        acc = np.stack([self._rc_last[j][1] for j in RC_SMPL])
        return self.rc.step(ori, acc)

    def _fit_rc_alignment(self):
        """Per segment, the constant C with NLF's SMPL rotation ~ RobustCap's C, on the SMPL frames."""
        A = np.stack([p[0] for p in self._rc_pairs]); B = np.stack([p[1] for p in self._rc_pairs])
        self._rc_C = np.tile(np.eye(3), (24, 1, 1))
        res = []
        for s in kin.SEG:
            ok = np.isfinite(A[:, s]).all((1, 2)) & np.isfinite(B[:, s]).all((1, 2))
            if ok.sum() < 5:
                continue
            self._rc_C[s] = _proj_so3(np.einsum('tba,tbc->ac', A[ok, s], B[ok, s]))
            res.append(float(np.median(_angle_deg(A[ok, s] @ self._rc_C[s], B[ok, s]))))
        self.logger.info("[KF] RobustCap -> NLF SMPL frames aligned on %d frames: median residual per segment "
                         "%.1f deg (max %.1f)", len(A), float(np.median(res)), float(np.max(res)))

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

    def markers(self):
        """(M, 3) landmarks of the current state."""
        return self.jk.markers(self.pf.p)

    def step(self, X, sigma, raw_imu, vis_bad=False):
        """One frame after the calibration: the filters' landmarks (M, 3) in the world.
        ``X`` (M,3) fused NLF landmarks (NaN rows for unseen ones) with their
        ``sigma`` (M,), or None when nobody was seen; ``vis_bad``: the pelvis is at
        the image border (no landmark update)."""
        t = time.perf_counter()
        dt = self.settings.dt if self._t_last is None else t - self._t_last
        dt = float(np.clip(dt, 0.2 * self.settings.dt, 5 * self.settings.dt))
        self._t_last = t
        jk, pf = self.jk, self.pf
        if self.prior == "robustcap":
            glob, vreg, _ = self._rc_step(raw_imu)
            # 1 pelvis predict with RobustCap's regressed root velocity
            pf.predict(vreg, dt)
            # 2 joint filter: every segment takes RobustCap's rotation, aligned (--rot-all --rot-align)
            jk.predict(dt)
            for s in kin.SEG:
                if np.isfinite(glob[s]).all():
                    jk.update_rot(s, glob[s] @ self._rc_C[s], self.sig_rot2 * np.eye(3))
        else:
            imu = {idx: (R @ self._C[idx][1], a) for idx, (R, a) in self._fresh(raw_imu).items()
                   if idx in self._C}
            pel = next((idx for idx, (j, _) in self._C.items() if j == 0 and idx in imu), None)
            a = None if pel is None else self._C[pel][1].T @ imu[pel][1]      # pelvis frame -> SMPL pelvis frame
            pf.predict(jk.G[0], a, jk.pelvis_rot_cov_world(), dt)
            jk.predict(dt)
            for idx, (R, _) in imu.items():
                jk.update_rot(self._C[idx][0], R, self.sig_imu2 * np.eye(3))
        if X is not None and not vis_bad:
            jk.update_markers(X, sigma, pf.p, pf.pos_cov())
            # 3 pelvis NLF update, R_p fixed
            pf.update_nlf(X[self.pel], sigma[self.pel], jk.G[0])
        return jk.markers(pf.p)
