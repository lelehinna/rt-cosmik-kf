"""Pelvis position filter: error-state EKF on (v, p), causal.

Ported from the offline IMU + NLF fusion (kf2/pelvis_filter.py,
``PelvisPosFilter``, v4) without the foot-contact part. The filter equations
are unchanged; the differences are the time step passed to :meth:`predict`, the
world's gravity given at construction (RT-COSMIK's world is Z-up) and the
acceleration noise given at construction.

The pelvis rotation R_p is not a state here: it comes from the joint filter
and enters as a fixed input with its covariance.

Predict, with the pelvis IMU specific force a in the SMPL pelvis frame:
    v <- v + (R_p a + g) dt;  p <- p + v dt + 1/2 (R_p a + g) dt^2.
    Q: white acceleration sigma_acc (m/s^2/sqrt(Hz)) + the R_p uncertainty
    mapped to acceleration.
NLF update, position only: the 4 pelvis markers, h_k = p + R_p c_k, H = [0 I];
iterated (3), Student-t weights, sigma floor 15 mm, gate 0.10.
"""
import numpy as np

from rtcosmik.kf.kin import skew

NU = 4.0
SIG_MK_MIN = 0.015
SIG_GATE = 0.10


class PelvisPosFilter:
    def __init__(self, p0, c, gravity=(0.0, 0.0, -9.81), sigma_acc=0.5):
        self.v = np.zeros(3); self.p = np.array(p0, float); self.c = c   # c (4,3) pelvis markers, pelvis frame
        self.g = np.asarray(gravity, float); self.sa = float(sigma_acc)
        self.P = np.diag([0.5 ** 2] * 3 + [0.05 ** 2] * 3)

    def predict(self, Rp, a, Sig_R, dt):
        """a: specific force in the pelvis frame, or None: no IMU, constant velocity."""
        if a is None:
            Ra = -self.g; acc = np.zeros(3)
        else:
            Ra = Rp @ a; acc = Ra + self.g
        F = np.eye(6); F[3:6, 0:3] = dt * np.eye(3)
        Q = np.zeros((6, 6)); qa = self.sa ** 2
        Q[0:3, 0:3] = qa * dt * np.eye(3) + (skew(Ra) @ Sig_R @ skew(Ra).T * dt ** 2 if a is not None else 0)
        Q[3:6, 3:6] = qa * dt ** 3 / 3 * np.eye(3); Q[0:3, 3:6] = Q[3:6, 0:3] = qa * dt ** 2 / 2 * np.eye(3)
        self.p = self.p + self.v * dt + 0.5 * acc * dt ** 2
        self.v = self.v + acc * dt
        self.P = F @ self.P @ F.T + Q; self.P = 0.5 * (self.P + self.P.T)

    def update_nlf(self, M, sig, Rp, iters=3):
        """M (4,3) pelvis markers, sig (4,), Rp fixed. h is linear in p, so the iterations only refresh the weights."""
        ok = np.isfinite(M).all(1) & (np.nan_to_num(sig, nan=9.0) <= SIG_GATE)
        if not ok.any():
            return None
        s2 = np.maximum(np.nan_to_num(sig, nan=1.0), SIG_MK_MIN) ** 2
        H = np.zeros((3 * ok.sum(), 6))
        for q in range(ok.sum()):
            H[3 * q:3 * q + 3, 3:6] = np.eye(3)
        v0, p0 = self.v.copy(), self.p.copy(); dx = np.zeros(6)
        y = (M - (p0 + self.c @ Rp.T))[ok].reshape(-1)
        for it in range(iters):
            r = M - ((p0 + dx[3:6]) + self.c @ Rp.T)
            wts = np.where(ok, (NU + 3) / (NU + np.nan_to_num((r ** 2).sum(1)) / s2), np.nan)
            S = H @ self.P @ H.T + np.diag(np.repeat(s2[ok] / wts[ok], 3))
            K = np.linalg.solve(S, H @ self.P).T
            dx = K @ y
        self.v, self.p = v0 + dx[0:3], p0 + dx[3:6]
        self.P = self.P - K @ H @ self.P; self.P = 0.5 * (self.P + self.P.T)
        return wts

    def pos_cov(self):
        return self.P[3:6, 3:6]


class PelvisVelFilter:
    """Ported from the offline fusion (kf2/pelvis_filter.py ``PelvisVelFilter``, v5), without the contact part and
    the chi2 gate. State p only; velocity is not a state: predict with a root velocity v_hat from a learned prior
    (RobustCap's regressed root velocity, world, m/s), p <- p + v_hat dt, Sigma_pp += sigma_v^2 dt^2 I (sigma_v
    hand-set). NLF update as PelvisPosFilter's: the 4 pelvis markers, position only, R_p fixed."""

    def __init__(self, p0, c, sigma_v):
        self.p = np.array(p0, float); self.c = c; self.sv = float(sigma_v)
        self.P = np.diag([0.05 ** 2] * 3)
        self.v = np.full(3, np.nan)

    def predict(self, v_hat, dt):
        self.p = self.p + np.asarray(v_hat, float) * dt
        self.P = self.P + self.sv ** 2 * dt ** 2 * np.eye(3)

    def update_nlf(self, M, sig, Rp, iters=3):
        ok = np.isfinite(M).all(1) & (np.nan_to_num(sig, nan=9.0) <= SIG_GATE)
        if not ok.any():
            return None
        s2 = np.maximum(np.nan_to_num(sig, nan=1.0), SIG_MK_MIN) ** 2
        H = np.tile(np.eye(3), (int(ok.sum()), 1))
        p0 = self.p.copy(); y = (M - (p0 + self.c @ Rp.T))[ok].reshape(-1); dx = np.zeros(3)
        for it in range(iters):
            r = M - ((p0 + dx) + self.c @ Rp.T)
            wts = np.where(ok, (NU + 3) / (NU + np.nan_to_num((r ** 2).sum(1)) / s2), np.nan)
            S = H @ self.P @ H.T + np.diag(np.repeat(s2[ok] / wts[ok], 3))
            K = np.linalg.solve(S, H @ self.P).T
            dx = K @ y
        self.p = p0 + dx
        self.P = self.P - K @ H @ self.P; self.P = 0.5 * (self.P + self.P.T)
        return wts

    def pos_cov(self):
        return self.P
