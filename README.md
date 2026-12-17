<h1 align="center">RT-COSMIK-KF</h1>

<p align="center">
  <b>Real-time whole-body biomechanics from cameras and IMUs.</b><br>
  RT-COSMIK v1.0.0 with a live IMU + NLF Kalman filter between the pose estimator and the inverse kinematics.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-BSD--2--Clause-D53920" alt="License: BSD-2-Clause"></a>
  <img src="https://img.shields.io/badge/python-3.10-D53920" alt="Python 3.10">
  <img src="https://img.shields.io/badge/based%20on-RT--COSMIK%20v1.0.0-D53920" alt="Based on RT-COSMIK v1.0.0">
  <img src="https://img.shields.io/badge/status-live%20testing-D53920" alt="Status: live testing">
</p>

<p align="center">
  <a href="#how-it-works">How it works</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#run-live-with-imus">Run live</a> ·
  <a href="#configuration">Configuration</a> ·
  <a href="#status">Status</a>
</p>

This repository is a fork of [RT-COSMIK](https://github.com/Gepetto/rt-cosmik)
(LAAS-CNRS and NUS), tag `v1.0.0`. It adds one thing: a Kalman filter that
fuses the 3D landmarks NLF estimates from the cameras with wearable IMUs, so
that the body keeps being tracked when the cameras lose part or all of it. It
sits between RT-COSMIK's low-pass filter and its inverse kinematics: the
filtered NLF landmarks update it, and its landmarks go to the IK; everything else (cameras, calibration, model, IK, viewer, outputs)
is RT-COSMIK's.

The filter is switched on by a single setting, `kf_enabled`. Off (the default),
this code runs exactly as RT-COSMIK v1.0.0.

- **Camera + IMU fusion.** NLF landmarks of every view, fused as RT-COSMIK does,
  and six WT901 WiFi IMUs (shanks, forearms, head, pelvis).
- **Learned inertial prior.** [RobustCap](https://github.com/shaohua-pan/RobustCap)
  run IMU-only gives every body segment's orientation and the root velocity,
  which the filter fuses with the cameras (the configuration that did best in
  the offline study, "v10 C").
- **Two filters.** A joint filter estimates the orientation of 16 SMPL body
  segments; a pelvis filter estimates the root position.
- **Tracking through occlusion.** Frames where a landmark or the whole person
  is not seen are still estimated, from the IMUs and the filter's prediction.
- **Self-calibrating.** The IMU mounting and heading, and the person's body
  (segment lengths, landmark positions on the segments), are calibrated online
  during the first seconds of a session. No calibration pose is needed beyond
  RT-COSMIK's own.

## How it works

For every set of synchronized images:

1. **Estimate landmarks in each view.** YOLO finds the person and
   [NLF](https://github.com/isarandi/nlf) regresses 43 3D anatomical landmarks in
   each camera's frame, with an uncertainty for each (RT-COSMIK).
2. **Fuse and filter the views.** The landmarks of all cameras are brought into
   the world frame, averaged with weights from their uncertainty, then low-pass
   filtered (RT-COSMIK).
3. **Read the IMUs and run RobustCap.** The latest reading of each IMU, turned
   into the orientation and acceleration of its body segment in the world by its
   calibration, goes through RobustCap IMU-only: the 24 SMPL segment rotations and
   the regressed root velocity.
4. **Filter** (new). The joint filter predicts each segment's orientation at
   constant angular velocity, then corrects it with RobustCap's rotations and with
   the filtered landmarks; the pelvis filter predicts the root with RobustCap's
   velocity and corrects it with the four pelvis landmarks. While the pelvis is
   outside the image, the landmarks are not used. The 43 landmarks of the
   filter's state are the output.
5. **Fit the model to the person, once, and solve the inverse kinematics.** As
   in RT-COSMIK, on the filter's landmarks: the pelvis position and orientation
   and 36 joint angles.

A session starts with a **calibration window** of `kf_calib_s` seconds (20 by
default) of frames in which the person is seen. During it the output is
RT-COSMIK's own (landmarks low-pass filtered, then the IK) while the filter
collects what it needs:

- every frame, the IMU readings and the landmarks, to calibrate each IMU against
  the segment frame the landmarks give (the same online calibration as the
  imu-branch of RT-COSMIK, starting from the files in `config/imu_params`);
- every few frames, NLF's SMPL fit of the person, to align each IMU with its
  SMPL segment and to fit the person's body for the filter.

Then RobustCap starts on the calibrated IMUs, and for `kf_rc_align_s` more
seconds (5 by default) each segment's rotation from RobustCap's frame to NLF's
SMPL frame is fitted. The log then says `[KF] started`, and from the next frame on the filter's
landmarks go to the IK.

The code of the filter is in [`src/rtcosmik/kf`](src/rtcosmik/kf), the IMU
receiver and calibration in [`src/rtcosmik/sensor`](src/rtcosmik/sensor), and the
hook into the pipeline in `FramePipeline._process_kf`
([`frame_pipeline.py`](src/rtcosmik/pipeline/frame_pipeline.py)). More in
[docs/kf-live.md](docs/kf-live.md).

## Quick start

Installation is RT-COSMIK's. You need Linux, an NVIDIA GPU, Docker and the
NVIDIA Container Toolkit; see [docs/installation.md](docs/installation.md) to
install without Docker.

```bash
git clone https://github.com/lelehinna/rt-cosmik-kf.git
cd rt-cosmik-kf
docker/run.sh                     # builds the image the first time
# inside the container, once:
scripts/bash/fetch_models.sh      # pose estimator and person detector
python3 scripts/python/core/run_ocp_codegen.py --backend acados --profile realtime
```

RobustCap is not part of this repository. Install it as its
[README](https://github.com/shaohua-pan/RobustCap) says, in its own Python 3.11
environment, with its weights (`sig_mp`) and the SMPL model it needs
(`models/SMPL_male.pkl`, from [smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de)).
`rc_dir` in `settings.py` is its folder, holding `src/` (its code), `venv/` (its
virtual environment) and `work/` (`models/`, `data/weights/`); `rc_python` is its
Python 3.11. Without it, `kf_prior = "none"` runs the filter on the calibrated
IMUs alone.

RT-COSMIK's sample trial runs without cameras or IMUs, with the filter off:

```bash
scripts/bash/fetch_sample.sh
python3 scripts/python/core/run_pipeline.py \
    --dataset data/comfi_sample --participant 2112 --task RobotWelding
```

The viewer is at <http://127.0.0.1:8080>.

## Run live with IMUs

**What you need**: RT-COSMIK's setup (a Linux computer with an NVIDIA GPU, one to
four calibrated USB webcams; see [Your own cameras](docs/own-cameras.md)), six
WT901 WiFi IMUs sending to this computer, one UDP port each, on the forearms, the
shanks, the head and the pelvis, and RobustCap installed (see
[Quick start](#quick-start)).

**1. Calibrate the cameras and the world frame** as in RT-COSMIK
([docs/calibration.md](docs/calibration.md)). The world frame must be Z-up (the
floor's), as the wand gives it.

**2. Set up the IMUs.** In `settings.py`, `imu_ports` gives each IMU's port and
`imu_segments` the segment it is strapped to, at the same index;
`imu_active_indices` the ones to use. Check them:

```bash
python3 scripts/python/core/run_imu.py
```

It prints each IMU's rate and angles: move one sensor at a time and check that
the right row changes.

**3. Switch the filter on** in `settings.py`, and say who is in front of the
cameras:

```python
kf_enabled = True
human_height = 1.70; human_weight = 60.0; human_gender = "f"
```

**4. Run live.**

```bash
python3 scripts/python/core/run_pipeline.py --online --cameras 0 2 4 6
```

- Stand still, fully in view, for a second: the model is scaled to you.
- Then move for about 25 s in view, all limbs: the IMUs, RobustCap's alignment
  and the filter calibrate. The log reports each IMU's calibration residual,
  RobustCap's alignment, then `[KF] started`. An IMU without calibration files in
  `config/imu_params` (the head's, at first) is calibrated online only.
- From then on, walking out of view or being occluded keeps the estimate going.
- Press `c` to recalibrate for a new person: the filter calibrates again too.

Recording, outputs and the viewer are RT-COSMIK's (see
[docs/live.md](docs/live.md) and [docs/outputs.md](docs/outputs.md));
`markers.csv` holds the filter's landmarks once it runs. With `--replay` there
are no live IMUs: the filter then runs on the cameras only.

## Configuration

Everything is in [`settings.py`](settings.py), as in RT-COSMIK: uncomment a line
to change it. The settings this fork adds:

| Setting | Default | What it does |
|---|---|---|
| `kf_enabled` | `False` | The IMU receiver and the Kalman filter. `False`: RT-COSMIK v1.0.0 unchanged. |
| `kf_calib_s` | `20.0` | Seconds of tracked frames in the calibration window. |
| `kf_smpl_every` | `4` | Frames between two NLF SMPL fits in the window (GPU cost). |
| `kf_imu_sigma_deg` | `3.0` | IMU orientation noise, degrees per axis (`kf_prior = "none"`). |
| `kf_prior` | `"robustcap"` | RobustCap IMU-only drives the filter; `"none"`: the calibrated IMU orientations and the pelvis IMU's acceleration. |
| `kf_rc_align_s` | `5.0` | Seconds after the calibration window to align RobustCap to NLF. |
| `kf_rot_sigma_deg`, `kf_vel_sigma` | `3.0`, `0.2` | RobustCap's rotation (deg per axis) and root velocity (m/s) noise. |
| `kf_vis_gate` | `True` | No landmark update while the pelvis is outside the image. |
| `rc_device` | `"cpu"` | Where RobustCap runs (`"cuda"`: the GPU). About 17 ms a frame on the CPU. |
| `kf_acc_sigma` | `0.5` | Pelvis acceleration noise, m/s²/√Hz (`kf_prior = "none"`). |
| `imu_active_indices` | `(0, 1, 2, 3, 4, 5)` | The IMUs used, indices into `imu_ports` (one UDP port each, from 1399) and `imu_segments` (the segment each is on). |
| `imu_calib_save` | `True` | Write the online IMU calibration back to `config/imu_params` (old files kept as `*.bak_<time>`). |

The RT-COSMIK settings a live session usually changes:

| Setting | Default | What it does |
|---|---|---|
| `cameras` | `(0, 2, 4, 6)` | The calibrated cameras to use, by calibration id. |
| `human_height`, `human_weight`, `human_gender` | `1.80`, `70.0`, `"m"` | The person, for live runs. |
| `no_trial` | `"test"` | Name of the live recording: `output/<no_trial>/`. |
| `ik_type` | `"mhe"` | Moving-horizon inverse kinematics, or `"sbs"` to solve each frame on its own. |

All of RT-COSMIK's settings are described in
[docs/configuration.md](docs/configuration.md).

## Status

Work in progress, for live testing. Checked so far: RT-COSMIK's unit tests pass,
and the filter runs on synthetic data (about 6 ms per frame on the CPU). Not yet
measured live or against motion capture.

The filter follows the offline study's best configuration (v10 C: RobustCap
IMU-only rotations for every segment, aligned to NLF's SMPL frames, its regressed
root velocity, the pelvis visibility gate, no foot contact). RobustCap was trained
at 60 Hz and runs here once per processed frame, at the camera rate, without
resampling. RobustCap and the filter add about 17 ms and 6 ms a frame on the CPU.

## Based on RT-COSMIK

RT-COSMIK is developed by [LAAS-CNRS](https://www.laas.fr) and
[NUS](https://www.nus.edu.sg); its documentation is the
[RT-COSMIK book](https://gepetto.github.io/rt-cosmik/), and the pages of
[`docs/`](docs) other than `kf-live.md` are its own. If you use this work,
please cite RT-COSMIK:

> Maxime Sabbah\*, Kahina Chalabi\*, Mohamed Adjel, Mathilde Lalanne, Leslie
> Zhuye Lu, Harold Soh, Guilhem Saurel, Bruno Watier and Vincent Bonnet,
> "RT-COSMIK: a Real-Time low-Cost and Open-Source toolbox for Markerless Inverse
> Kinematics," *IEEE Transactions on Industrial Informatics*, under review.
>
> <sub>\*Equal contribution.</sub>

```bibtex
@article{rtcosmik2026,
  title   = {{RT-COSMIK}: a Real-Time low-Cost and Open-Source toolbox for Markerless Inverse Kinematics},
  author  = {Sabbah, Maxime and Chalabi, Kahina and Adjel, Mohamed and Lalanne, Mathilde and
             Lu, Leslie Zhuye and Soh, Harold and Saurel, Guilhem and Watier, Bruno and
             Bonnet, Vincent},
  journal = {IEEE Transactions on Industrial Informatics},
  year    = {2026},
  note    = {Under review}
}
```

## License

[BSD 2-Clause](LICENSE), as RT-COSMIK.
