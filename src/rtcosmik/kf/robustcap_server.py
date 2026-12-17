"""RobustCap (Pan et al. 2023, net.sig_mp), IMU-only, one frame per request: the Kalman filter's prior.

Run by :class:`rtcosmik.kf.robustcap.RobustCapClient` in RobustCap's own Python environment (it needs
Python 3.11 and its own torch), never imported by RT-COSMIK:

    <rc_python> -s robustcap_server.py <rc_dir>

<rc_dir> holds RobustCap's code in src/, its venv in venv/ and its working folder in work/ (models/SMPL_male.pkl,
data/weights/sig_mp/best_weights.pt), as RobustCap's README sets them up. RobustCap's code is not changed: as in
the offline study (kf2/run_robustcap.py), read-only forward hooks take the regressed root velocity
(rnn3.linear2) and the foot-contact logits (rnn8.linear2).

Protocol, on stdin / stdout, pickled numpy arrays, one message per frame:
    request  {"ori": (6,3,3), "acc": (6,3), "gravity": (3,), "first": bool}
             IMU orientations (SMPL segment -> frame F) and free accelerations (m/s^2, in F) in RobustCap's order
             [L_LowArm, R_LowArm, L_LowLeg, R_LowLeg, Head, Pelvis]; gravity's unit direction in F.
    reply    {"glob": (24,3,3) global SMPL rotations in F, "vreg": (3,) regressed root velocity in F (m/s),
              "contact": (2,) [left, right] foot-contact probability, "ms": float}
The vision branch is off: the 2D keypoints are zeros with confidence 0, so every frame takes the inertial path.
"""
import os
import pickle
import site
import sys
import time


def main(rc_dir):
    site.addsitedir(os.path.join(rc_dir, "venv", "lib", "python3.11", "site-packages"))
    src = os.path.join(rc_dir, "src")
    sys.path.insert(0, src)
    os.chdir(os.path.join(rc_dir, "work"))
    out = sys.stdout.buffer
    sys.stdout = sys.stderr            # RobustCap's prints must not reach the protocol stream
    import importlib
    import importlib.util as iu
    import numpy as np
    import torch
    # RobustCap's own modules, from rc_dir/src (imported by name: they are not RT-COSMIK dependencies)
    config = importlib.import_module("config")
    spec = iu.spec_from_file_location("articulate.utils.torch", os.path.join(src, "articulate/utils/torch/rnn.py"))
    mod = iu.module_from_spec(spec); spec.loader.exec_module(mod); sys.modules["articulate.utils.torch"] = mod
    Net = importlib.import_module("net.sig_mp").Net
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = Net().to(dev)
    net.load_state_dict(torch.load(os.path.join(config.paths.weight_dir, Net.name, "best_weights.pt"),
                                   weights_only=True, map_location=dev))
    net.eval()
    hk = {}
    net.rnn3.linear2.register_forward_hook(lambda m, i, o: hk.__setitem__("vr", o.detach().view(3)))
    net.rnn8.linear2.register_forward_hook(lambda m, i, o: hk.__setitem__("c", o.detach().view(-1).sigmoid()))
    parents = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
    j2dc = torch.zeros(33, 3, device=dev)
    pickle.dump({"ready": True, "device": str(dev)}, out); out.flush()
    inp = sys.stdin.buffer
    with torch.no_grad():
        while True:
            try:
                req = pickle.load(inp)
            except EOFError:
                return
            t0 = time.perf_counter()
            if req.get("first"):
                net.reset_states()
            net.gravityc = torch.as_tensor(req["gravity"], dtype=torch.float32, device=dev)
            ori = torch.as_tensor(req["ori"], dtype=torch.float32, device=dev)
            acc = torch.as_tensor(req["acc"], dtype=torch.float32, device=dev)
            ft = torch.zeros(3, device=dev) if req.get("first") else None
            pose, _tran = net.forward_online(j2dc, acc, ori, first_tran=ft, first_frame=bool(req.get("first")))
            loc = pose.view(24, 3, 3).cpu().numpy().astype(np.float64)
            glob = np.empty_like(loc); glob[0] = loc[0]
            for j in range(1, 24):
                glob[j] = glob[parents[j]] @ loc[j]
            vreg = (ori[-1] @ hk["vr"] * config.vel_scale).cpu().numpy().astype(np.float64)
            pickle.dump({"glob": glob, "vreg": vreg, "contact": hk["c"].cpu().numpy().astype(np.float64),
                         "ms": (time.perf_counter() - t0) * 1e3}, out)
            out.flush()


if __name__ == "__main__":
    main(sys.argv[1])
