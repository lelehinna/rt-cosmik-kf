"""SMPL kinematics of the KF (ported unchanged from the offline fusion, kf2/lib/kin.py): segment subset, SO(3)
helpers, the body model fitted on the calibration window, and SMPL global rotations from a pose."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
SEG = [0, 1, 2, 3, 4, 5, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19]      # filter segments (ProbIP sensor + reduced)
END = {7: 4, 8: 5, 20: 18, 21: 19}                                   # ankles / wrists: end points, no own state
SI = {j: i for i, j in enumerate(SEG)}


def skew(v):
    v = np.asarray(v, float)
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def exp(w):
    return Rot.from_rotvec(w).as_matrix()


def log(R):
    return Rot.from_matrix(R).as_rotvec()


def fit_body(Gw, J, Xm, mask, force=None):
    """Bone vectors and marker offsets from NLF on the calibration frames.
    Gw (T,24,3,3) NLF SMPL global rotations, J (T,24,3) NLF SMPL joints (world), Xm (T,M,3) NLF markers, mask (T,)
    bone[j] = mean G_parent^T (J_j - J_parent)   (= SMPL J(beta) offsets, NLF betas averaged over the window)
    marker k -> segment with the smallest spread of its local offset o = G_s^T (x - J_s); off[k] = mean o.
    force {k: s}: fixed assignment for marker k (anatomical prior)."""
    G, P, X = Gw[mask], J[mask], Xm[mask]
    bone = {}
    for j in SEG[1:] + list(END):
        p = PARENTS[j]
        bone[j] = np.einsum('tba,tb->ta', G[:, p], P[:, j] - P[:, p]).mean(0)
    seg_of, off, spread = [], [], []
    for k in range(X.shape[1]):
        best = None
        for s in ([force[k]] if force and k in force else SEG):
            o = np.einsum('tba,tb->ta', G[:, s], X[:, k] - P[:, s])
            sp = float(np.sqrt(np.trace(np.cov(o.T))))
            if best is None or sp < best[0]:
                best = (sp, s, o.mean(0))
        spread.append(best[0]); seg_of.append(best[1]); off.append(best[2])
    return bone, np.array(seg_of), np.array(off), np.array(spread)


def fk(G, root, bone):
    """G (16,3,3) segment globals (SEG order), root (3,) -> joint positions dict j -> (3,) for SEG and END."""
    p = {0: root}
    for j in SEG[1:] + list(END):
        q = PARENTS[j]
        p[j] = p[q] + G[SI[q]] @ bone[j]
    return p


def chain(j):
    """Ancestors of joint j from the root's child down, as (segment whose rotation moves it, bone child) pairs."""
    out = []
    while j != 0:
        out.append((PARENTS[j], j)); j = PARENTS[j]
    return out[::-1]


def smpl_global(pose):
    """(T,72) SMPL axis-angle pose (root global) -> (T,24,3,3) global rotations (NaN rows stay NaN)."""
    pose = np.asarray(pose, float).reshape(len(pose), -1)
    T = len(pose); loc = np.full((T, 24, 3, 3), np.nan); v = np.isfinite(pose).all(1)
    loc[v] = Rot.from_rotvec(pose[v, :72].reshape(-1, 3)).as_matrix().reshape(-1, 24, 3, 3)
    glb = np.empty_like(loc); glb[:, 0] = loc[:, 0]
    for j in range(1, 24):
        glb[:, j] = glb[:, PARENTS[j]] @ loc[:, j]
    return glb
