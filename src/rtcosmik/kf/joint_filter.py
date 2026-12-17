"""Joint (segment orientation) filter: error-state EKF on SO(3)^16, causal.

Ported from the offline IMU + NLF fusion (kf2/joint_filter.py, v4). The filter
equations are unchanged; the only differences are that the time step is passed
to :meth:`JointKF.predict` (the live pipeline does not run at a fixed 60 Hz)
and the imports.

State: for the 16 SMPL segments (``kin.SEG``, the pelvis included) the global
rotation G_s and the body-frame angular velocity w_s. Right perturbation
G = G_hat Exp(d). The root position p is not a state here: it comes from the
pelvis filter every frame, with its covariance.

Predict (constant velocity): G_s <- G_s Exp(w_s dt). Q: white angular
acceleration, hand-set per segment (Q_ALPHA, rad/s^2).
Rotation update: a segment orientation measurement Z (calibrated IMU), r =
Log(G_hat^T Z), H = I on d_s.
Marker update (NLF detection): iterated EKF (3 re-linearisations) on the NLF
markers, x_k = p + FK(G, bones) + G_seg(k) o_k, Student-t weights
w_k = (nu+3)/(nu + |r_k|^2/sigma_k^2), nu = 4, sigma_k = max(NLF sigma, 15 mm),
markers with NLF sigma > 0.10 dropped. The root-position uncertainty enters as
correlated measurement noise.
"""
import numpy as np

from rtcosmik.kf import kin
from rtcosmik.kf.kin import skew, exp, log

NU = 4.0
SIG_MK_MIN = 0.015
SIG_GATE = 0.10
Q_ALPHA = {0: 15, 3: 15, 6: 15, 9: 15, 12: 15, 13: 15, 14: 15, 15: 30, 16: 30, 17: 30, 1: 30, 2: 30,
           18: 60, 19: 60, 4: 60, 5: 60}
SEGJ = list(kin.SEG)
JI = {s: i for i, s in enumerate(SEGJ)}
N = 6 * len(SEGJ)
ID = lambda s: 6 * JI[s]


class JointKF:
    def __init__(self, G0, bone, seg_of, off):
        """G0 (16,3,3) in kin.SEG order; bone, seg_of, off from kin.fit_body."""
        self.G = G0.copy(); self.w = np.zeros((len(SEGJ), 3))
        self.bone, self.seg_of, self.off = bone, seg_of, off
        P = np.zeros(N); q = np.zeros(N)
        for s in SEGJ:
            P[ID(s):ID(s) + 3] = np.radians(5) ** 2; P[ID(s) + 3:ID(s) + 6] = 1.0
            q[ID(s):ID(s) + 3] = 1e-8; q[ID(s) + 3:ID(s) + 6] = Q_ALPHA[s] ** 2
        self.P = np.diag(P); self._q = q          # Q = diag(q) dt on w (rate), 1e-8 on d
        self.chains = [kin.chain(s) for s in seg_of]
        self.mk = np.arange(len(seg_of))

    def predict(self, dt):
        F = np.eye(N)
        for s in SEGJ:
            i = kin.SI[s]; E = exp(self.w[JI[s]] * dt); a = ID(s)
            F[a:a + 3, a:a + 3] = E.T; F[a:a + 3, a + 3:a + 6] = dt * np.eye(3)
            self.G[i] = self.G[i] @ E
        Q = self._q.copy()
        for s in SEGJ:
            Q[ID(s) + 3:ID(s) + 6] *= dt
        self.P = F @ self.P @ F.T + np.diag(Q)

    def _inject(self, dx, G, w):
        G2 = G.copy()
        for s in SEGJ:
            G2[kin.SI[s]] = G[kin.SI[s]] @ exp(dx[ID(s):ID(s) + 3])
        return G2, w + dx.reshape(-1, 6)[:, 3:]

    def update_rot(self, s, Z, Sig):
        a = ID(s)
        r = log(self.G[kin.SI[s]].T @ Z)
        K = self.P[:, a:a + 3] @ np.linalg.inv(self.P[a:a + 3, a:a + 3] + Sig)
        self.G, self.w = self._inject(K @ r, self.G, self.w)
        self.P = self.P - K @ self.P[a:a + 3, :]; self.P = 0.5 * (self.P + self.P.T)

    def h_and_H(self, G, p):
        J = kin.fk(G, p, self.bone); M = len(self.mk)
        z = np.empty((M, 3)); H = np.zeros((3 * M, N)); Jp = np.zeros((3 * M, 3))
        for r, k in enumerate(self.mk):
            s = self.seg_of[k]; Gs = G[kin.SI[s]]
            z[r] = J[s] + Gs @ self.off[k]
            rows = slice(3 * r, 3 * r + 3)
            for q, j in self.chains[k]:
                H[rows, ID(q):ID(q) + 3] += -G[kin.SI[q]] @ skew(self.bone[j])
            H[rows, ID(s):ID(s) + 3] += -Gs @ skew(self.off[k])
            Jp[rows] = np.eye(3)
        return z, H, Jp

    def markers(self, p):
        """(M, 3) markers of the current state, root at p."""
        J = kin.fk(self.G, p, self.bone)
        return np.array([J[s] + self.G[kin.SI[s]] @ o for s, o in zip(self.seg_of, self.off)])

    def update_markers(self, X, sig, p, Sig_pose, iters=3):
        """X (M,3), sig (M,), p root (3,), Sig_pose (3,3) root-position covariance."""
        X = X[self.mk]; sig = sig[self.mk]
        ok = np.isfinite(X).all(1) & (np.nan_to_num(sig, nan=9.0) <= SIG_GATE)
        if not ok.any():
            return None
        s2 = np.maximum(np.nan_to_num(sig, nan=1.0), SIG_MK_MIN) ** 2
        rows = np.repeat(ok, 3)
        G0, w0 = self.G.copy(), self.w.copy(); G, w = G0, w0; dx = np.zeros(N)
        for it in range(iters):
            z, H, Jp = self.h_and_H(G, p)
            r = X - z
            wts = np.where(ok, (NU + 3) / (NU + np.nan_to_num((r ** 2).sum(1)) / s2), np.nan)
            Hs, Js = H[rows], Jp[rows]
            R = np.diag(np.repeat(s2[ok] / wts[ok], 3)) + Js @ Sig_pose @ Js.T
            y = np.nan_to_num(r[ok]).reshape(-1) + Hs @ dx
            S = Hs @ self.P @ Hs.T + R
            K = np.linalg.solve(S, Hs @ self.P).T
            dx = K @ y
            G, w = self._inject(dx, G0, w0)
        self.G, self.w = G, w
        self.P = self.P - K @ Hs @ self.P; self.P = 0.5 * (self.P + self.P.T)
        out = np.full(len(self.seg_of), np.nan); out[self.mk] = wts
        return out

    def seg_cov(self, s):
        return self.P[ID(s):ID(s) + 3, ID(s):ID(s) + 3]

    def pelvis_rot_cov_world(self):
        G0 = self.G[0]; return G0 @ self.seg_cov(0) @ G0.T
