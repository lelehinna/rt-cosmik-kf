# IMU + NLF Kalman filter, live (`kf-live`)

This branch adds the IMU + NLF Kalman filter of the offline fusion study to the
live pipeline, behind one switch. With `kf_enabled = False` (the default) the
pipeline is RT-COSMIK v1.0.0, unchanged.

## Running it

In `settings.py`:

```python
kf_enabled = True         # starts the IMU receiver (WT901 WiFi, one UDP port per sensor);
                          # the filter's landmarks go to the IK
```

With `--replay` there are no live IMUs: the filter then runs on NLF only.

Then run the live pipeline as usual (`scripts/python/core/run_pipeline.py --online`).
`scripts/python/core/run_imu.py` checks the sensors first (rate, and which index moves).

1. The model calibrates on the first frame, as before (stand still, in view).
2. For the next `kf_calib_s` seconds (20 by default) of tracked frames the pipeline
   runs as without the filter (NLF -> IIR -> IK) while the filter calibrates: move
   around in view, all limbs. The log says `[IMU] ... calibration updated online`
   per IMU, `[KF] IMU ... -> SMPL segment ...` and then `[KF] started`.
3. From then on the filter's landmarks go to the IK, without the IIR filter, also
   on frames where nobody or not every landmark is seen (the filter then predicts
   from the IMUs; such frames are DEGRADED).

'c' (recalibrate for a new person) restarts the filter's calibration too.

## What runs

| Part | Where |
|---|---|
| IMU receiver (from imu-branch) | `src/rtcosmik/sensor/sensor.py`, started by `run_pipeline.py` when `kf_enabled` |
| IMU calibration (from imu-branch): yaml in `config/imu_params`, refined online against the landmarks' segment frames | `src/rtcosmik/sensor/calibration.py` |
| Joint filter (16 SMPL segment orientations), pelvis filter (root position / velocity) | `src/rtcosmik/kf/joint_filter.py`, `pelvis_filter.py` |
| Per-frame order, calibration window | `src/rtcosmik/kf/online.py` |
| Hook into the pipeline | `FramePipeline.process` / `_process_kf` in `src/rtcosmik/pipeline/frame_pipeline.py` |
| NLF SMPL fit (calibration window only) | `NLFEstimator.smpl` |

Per frame after the window: pelvis predict (pelvis IMU specific force) -> joint filter
predict, IMU orientation updates, NLF landmark update -> pelvis NLF update on the 4
pelvis landmarks -> the 43 landmarks of the state to the IK.

Not in this version: learned rotation / root-velocity priors (RobustCap, ProbIP) and
the foot-contact update of the offline study. Segments without an IMU follow the NLF
landmarks only.
