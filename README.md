<h1 align="center">RT-COSMIK-KF</h1>

<p align="center">
  <b>Real-time whole-body biomechanics from cameras + IMUs.</b><br>
  RT-COSMIK v1.0.0 + a live IMU / NLF Kalman filter before the inverse kinematics.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-BSD--2--Clause-D53920" alt="License: BSD-2-Clause"></a>
  <img src="https://img.shields.io/badge/python-3.10-D53920" alt="Python 3.10">
  <img src="https://img.shields.io/badge/based%20on-RT--COSMIK%20v1.0.0-D53920" alt="Based on RT-COSMIK v1.0.0">
  <img src="https://img.shields.io/badge/status-live%20testing-D53920" alt="Status: live testing">
</p>

<p align="center">
  <a href="#framework">Framework</a> ·
  <a href="#performance-offline">Performance</a> ·
  <a href="#install">Install</a> ·
  <a href="#live-test">Live test</a> ·
  <a href="#configuration">Configuration</a> ·
  <a href="#status">Status</a>
</p>

<p align="center"><img src="docs/assets/hero.gif" alt="RT-COSMIK live" width="720"></p>

| | |
|---|---|
| Base | [RT-COSMIK](https://github.com/Gepetto/rt-cosmik) `v1.0.0` (LAAS-CNRS, NUS) |
| Adds | Kalman filter: NLF landmarks + 6 WT901 IMUs + [RobustCap](https://github.com/shaohua-pan/RobustCap) IMU-only prior |
| Gain | tracking continues through occlusion and out of view |
| Switch | one setting, `kf_enabled` (off = RT-COSMIK v1.0.0 unchanged) |

## Framework

### Pipeline, every frame

```mermaid
flowchart LR
    CAM["Cameras 1-4"] --> NLF["YOLO + NLF<br/>43 landmarks / view"]
    NLF --> FUS["Fusion<br/>inverse-variance, world"]
    FUS --> IIR["IIR low-pass"]
    IMU["6 x WT901 IMU<br/>UDP"] --> CAL["IMU calibration<br/>(imu-branch)"]
    CAL --> RC["RobustCap IMU-only<br/>24 rotations + root velocity"]
    RC --> KF
    IIR --> KF["Kalman filter<br/>joint EKF SO3^16 + pelvis filter"]
    KF --> IK["IK mhe / sbs<br/>pelvis + 36 joint angles"]
    IK --> OUT["viewer · CSV · LSL"]
    classDef new fill:#D53920,color:#fff,stroke:#D53920
    class IMU,CAL,RC,KF new
```

<sub>Red: added by this fork. The rest is RT-COSMIK.</sub>

| Step | In | Out | Frequency |
|---|---|---|---|
| IIR | fused NLF landmarks (gaps filled by KF) | filtered landmarks | every frame |
| KF predict | constant angular velocity / RobustCap root velocity | state | every frame |
| KF update rot | RobustCap 16 segment rotations, σ 3° | joint state | every frame |
| KF update landmarks | filtered landmarks, iterated EKF, Student-t | joint + pelvis state | if pelvis in image |
| IK | 43 KF landmarks | q | every frame |

### Session timeline

```mermaid
gantt
    dateFormat s
    axisFormat %S s
    section Output
    RT-COSMIK (IIR -> IK)            :a1, 0, 25s
    KF -> IK                         :a2, after a1, 10s
    section KF
    IMU calibration + NLF SMPL fits  :b1, 0, 20s
    RobustCap -> NLF alignment       :b2, after b1, 5s
    running                          :b3, after b2, 10s
```

| Phase | Length | What is fitted |
|---|---|---|
| `calib` | `kf_calib_s` = 20 s of tracked frames | each IMU vs landmark segment frame (`solve_ab`, as imu-branch); IMU → SMPL; body (bones, landmark offsets) from NLF SMPL every `kf_smpl_every` frames |
| `align` | `kf_rc_align_s` = 5 s | RobustCap → NLF SMPL rotation per segment |
| `run` | until `c` / stop | KF landmarks → IK |

### Code

```text
rt-cosmik-kf/
├── settings.py                      # + IMU and KALMAN FILTER sections
├── config/imu_params/               # IMU calibration yaml (from imu-branch)
├── scripts/python/core/
│   ├── run_pipeline.py              # starts the IMU receiver when kf_enabled
│   └── run_imu.py                   # IMU check (from imu-branch)
├── src/rtcosmik/
│   ├── sensor/                      # IMU receiver + calibration
│   │   ├── sensor.py                #   WT901 UDP receiver (imu-branch)
│   │   ├── alignment.py             #   (imu-branch)
│   │   └── calibration.py           #   IMUCalibration: yaml + online solve_ab
│   ├── kf/                          # Kalman filter
│   │   ├── online.py                #   KFOnline: calib -> align -> run
│   │   ├── joint_filter.py          #   JointKF: error-state EKF on 16 SMPL segments
│   │   ├── pelvis_filter.py         #   PelvisPosFilter / PelvisVelFilter
│   │   ├── kin.py                   #   SMPL kinematics, body fit
│   │   ├── robustcap.py             #   client (subprocess)
│   │   └── robustcap_server.py      #   runs in RobustCap's Python 3.11
│   ├── pipeline/frame_pipeline.py   # _process_kf: IIR -> KF -> IK
│   └── front_end/nlf/estimator.py   # + NLF SMPL fit (calibration window)
└── docs/kf-live.md                  # details
```

## Performance (offline)

> **Offline** results of the same filter (offline study, config v10 C), single
> camera, CPU. **Not** a live measurement. "in / out" = person in / out of the
> camera view. Best per column in bold.

**TotalCapture, 46 runs (23 sequences × 2 cameras)**

| Method | JPE mm in / out | SIP ° in / out | TE cm in / out | Drift m |
|---|---|---|---|---|
| **KF (this repo)** | 36.1 / **44.2** | 12.9 / 13.6 | 12.5 / **30.8** | **0.25** |
| NLF only | **33.3** / 103.6 | 12.4 / 28.3 | **7.1** / 67.6 | – |
| RobustCap + NLF 2D | 37.0 / 45.1 | **11.9** / **12.2** | 24.8 / 41.3 | **0.25** |
| RobustCap + MediaPipe 2D | 43.2 / 47.4 | 13.7 / 12.8 | 26.3 / 50.5 | 0.29 |
| RobustCap IMU-only | 45.9 / 46.2 | 12.2 / 12.3 | 82.9 / 76.9 | 0.28 |

**TotalCapture S5 walking2, 8 cameras (mean over cameras)**

| Method | Joint angle ° in / out | Pelvis error in view mm | TE cm in / out | Drift m |
|---|---|---|---|---|
| **KF (this repo)** | **6.75** / **7.05** | **61** | 9.3 / **14.8** | **0.18** |
| NLF only | 8.54 / 22.94 | 65 | **8.4** / 63.1 | – |
| RobustCap + NLF 2D | 6.88 / 8.37 | 125 | – | 0.19 |
| RobustCap + MediaPipe 2D | 7.89 / 8.16 | 140 | – | 0.21 |
| RobustCap IMU-only | 7.25 / **7.05** | 617 | – | 0.21 |

| Metric | Meaning |
|---|---|
| JPE | joint position error, root aligned |
| SIP | hip + shoulder angle error |
| TE | root translation error |
| Drift | mean over out-of-view gaps of the max root error growth |

<sub>The KF rows use the visibility gate implemented here (no landmark update
while the pelvis is out of the image). A finer gate (only pelvis landmarks in the
image, offline "gate B") lowers TE to 7.6 / 21.9 cm (TotalCapture) and is not
ported yet.</sub>

**Live cost (CPU, measured on synthetic input)**

| Part | ms / frame |
|---|---|
| RobustCap IMU-only | ~17 |
| KF (predict + updates) | ~6 |

## Install

Requirements: RT-COSMIK's (Linux, NVIDIA GPU, Docker + NVIDIA Container Toolkit;
no Docker: [docs/installation.md](docs/installation.md)).

```bash
git clone https://github.com/lelehinna/rt-cosmik-kf.git
cd rt-cosmik-kf
docker/run.sh                     # builds the image the first time
# inside the container, once:
scripts/bash/fetch_models.sh      # NLF + YOLO
python3 scripts/python/core/run_ocp_codegen.py --backend acados --profile realtime
```

RobustCap (not in this repo; Python 3.11, own venv; see its
[README](https://github.com/shaohua-pan/RobustCap)):

```text
<rc_dir>/                 # settings.rc_dir, default /root/robustcap
├── src/                  # RobustCap code
├── venv/                 # its virtual environment
└── work/
    ├── models/SMPL_male.pkl     # from smpl.is.tue.mpg.de
    └── data/weights/sig_mp/     # RobustCap weights
```

```python
# settings.py
rc_python = "/path/to/python3.11"
# no RobustCap: kf_prior = "none"  (calibrated IMUs only)
```

Smoke test without hardware (KF off, RT-COSMIK sample):

```bash
scripts/bash/fetch_sample.sh
python3 scripts/python/core/run_pipeline.py \
    --dataset data/comfi_sample --participant 2112 --task RobotWelding
# viewer: http://127.0.0.1:8080
```

## Live test

**Hardware**

| Item | Count | Note |
|---|---|---|
| USB webcam | 1–4 | calibrated, [Your own cameras](docs/own-cameras.md) |
| WT901 WiFi IMU | 6 | one UDP port each, from 1399 |
| GPU computer | 1 | Linux, NVIDIA |

| IMU | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| UDP port (`imu_ports`) | 1399 | 1400 | 1401 | 1402 | 1403 | 1404 |
| Segment (`imu_segments`) | left shank | right shank | head | left forearm | right forearm | pelvis |
| Calibration yaml | ✓ | ✓ | – online only | ✓ | ✓ | ✓ |

**Steps**

```bash
# 1. cameras + Z-up world frame, as RT-COSMIK
#    -> docs/calibration.md

# 2. IMUs: move one sensor at a time, check the right row changes
python3 scripts/python/core/run_imu.py
```

```python
# 3. settings.py
kf_enabled = True
human_height = 1.70; human_weight = 60.0; human_gender = "f"
```

```bash
# 4. run
python3 scripts/python/core/run_pipeline.py --online --cameras 0 2 4 6
```

| t | Subject does | Expected log |
|---|---|---|
| 0 s | stand still, fully in view | `[KF] Kalman filter on, 6 IMUs: calibrating ...` · `[IMU] <i> -> '<segment>'` |
| 0–20 s | move all limbs, in view | – |
| ~20 s | keep moving | `[IMU] <i> '<segment>': calibration updated online` (or `NOT applied`) · `[KF] IMU <i> '<segment>' -> SMPL segment <j>: median residual ...` · `[KF] RobustCap IMU-only running` |
| ~25 s | keep moving | `[KF] RobustCap -> NLF SMPL frames aligned ...` · `[KF] started after ...` |
| > 25 s | test: occlusion, walk out of view | skeleton keeps moving; status `DEGRADED` when landmarks are held |
| any | press `c` | recalibrate person + KF |

| Warning | Meaning |
|---|---|
| `[IMU] <i> -> '<segment>': no calibration files` | online calibration only (head IMU, first run) |
| `[KF] RobustCap needs an IMU on SMPL segments ...` | an IMU is missing: KF runs with `kf_prior = "none"` |
| `[KF] RobustCap did not start (...)` | check `rc_dir` / `rc_python`: KF runs with `kf_prior = "none"` |

| Output | Where |
|---|---|
| landmarks (KF once running) | `output/<no_trial>/markers.csv` |
| joint angles, viewer, LSL | as RT-COSMIK: [docs/outputs.md](docs/outputs.md), [docs/live.md](docs/live.md) |

`--replay`: no live IMUs, KF runs on the cameras only.

## Configuration

`settings.py`: uncomment a line to change it. Added by this fork:

| Setting | Default | What it does |
|---|---|---|
| `kf_enabled` | `False` | IMU receiver + KF. `False` = RT-COSMIK v1.0.0 |
| `kf_calib_s` | `20.0` | s of tracked frames in the calibration window |
| `kf_smpl_every` | `4` | frames between NLF SMPL fits in the window (GPU) |
| `kf_prior` | `"robustcap"` | `"none"`: calibrated IMU rotations + pelvis IMU acceleration |
| `kf_rc_align_s` | `5.0` | s to align RobustCap to NLF |
| `kf_rot_sigma_deg`, `kf_vel_sigma` | `3.0`, `0.2` | RobustCap rotation (° / axis), root velocity (m/s) noise |
| `kf_imu_sigma_deg` | `3.0` | IMU rotation noise, ° / axis (`kf_prior = "none"`) |
| `kf_acc_sigma` | `0.5` | pelvis acceleration noise, m/s²/√Hz (`kf_prior = "none"`) |
| `kf_vis_gate` | `True` | no landmark update while the pelvis is out of the image |
| `rc_device` | `"cpu"` | RobustCap on `"cpu"` (~17 ms) or `"cuda"` |
| `imu_active_indices` | `(0, 1, 2, 3, 4, 5)` | IMUs used, indices into `imu_ports` / `imu_segments` |
| `imu_calib_save` | `True` | write online IMU calibration to `config/imu_params` (old: `*.bak_<time>`) |

RT-COSMIK settings usually changed live:

| Setting | Default | What it does |
|---|---|---|
| `cameras` | `(0, 2, 4, 6)` | calibrated cameras, by id |
| `human_height`, `human_weight`, `human_gender` | `1.80`, `70.0`, `"m"` | the person |
| `no_trial` | `"test"` | recording: `output/<no_trial>/` |
| `ik_type` | `"mhe"` | moving horizon, or `"sbs"` per frame |

All settings: [docs/configuration.md](docs/configuration.md). KF details: [docs/kf-live.md](docs/kf-live.md).

## Status

| Check | State |
|---|---|
| RT-COSMIK unit tests | ✅ pass |
| KF on synthetic input (CPU) | ✅ |
| RobustCap server (CPU) | ✅ |
| Live session | ⏳ to test |
| Live accuracy vs mocap | ⏳ not measured |

| Known limit | |
|---|---|
| RobustCap trained at 60 Hz | runs once per camera frame (~30 Hz), no resampling |
| IIR | 1–2 frames behind the IMU / RobustCap |
| WT901 accelerometer | assumed +9.81 m/s² up at rest |
| Calibration | ~25 s of movement in view per session |

## Based on RT-COSMIK

[RT-COSMIK book](https://gepetto.github.io/rt-cosmik/) · pages in [`docs/`](docs)
other than `kf-live.md` are RT-COSMIK's. If you use this work, please cite:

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
