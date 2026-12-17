"""Align a recorded IMU log to recorded video frames.

The camera CSV timestamps a frame when it is written to shared memory; the IMU
log timestamps a packet when it arrives. Both come from time.time() on the same
host, so a frame's IMU reading is simply the last packet that arrived at or
before that frame's timestamp -- which is exactly what the online pipeline sees
when it snapshots the shared dict. Replay and live therefore consume the same
values.

The camera timestamp is not the exposure instant: it includes ffmpeg decode and
pipe latency, an unknown constant offset that shows up as an IMU phase error.
"""

from datetime import datetime
from pathlib import Path

import numpy as np

#: Columns of the (n, 10) `rows` array written by IMUReceiverProcess.
ACC = slice(1, 4)
GYRO = slice(4, 7)
ANGLE = slice(7, 10)


def load_camera_times(path):
    """(n_frames,) epoch seconds, one per recorded frame."""
    frames, times = [], []
    with open(path) as handle:
        next(handle)                       # header
        for line in handle:
            counter, stamp = line.rstrip("\n").split(",", 1)
            frames.append(int(counter))
            times.append(datetime.strptime(
                stamp, "%Y-%m-%d %H:%M:%S.%f").timestamp())
    return np.asarray(frames), np.asarray(times)


def align_imu_to_frames(trial_dir, reference_camera, n_imus, max_age=0.2):
    """Per-frame IMU readings, held from the last packet before each frame.

    Returns:
        t_cam:  (F,)          frame timestamps
        acc:    (F, n, 3)     m/s^2, sensor axes
        gyro:   (F, n, 3)     deg/s, sensor axes
        angle:  (F, n, 3)     deg, sensor's own world convention
        valid:  (F, n) bool   False where no packet exists yet, or the held one
                              is older than max_age (a dropout, not a reading)
    """
    trial_dir = Path(trial_dir)
    _, t_cam = load_camera_times(trial_dir / f"camera_{reference_camera}_times.csv")

    log = np.load(trial_dir / "imu_raw.npz")
    rows, imu_idx = log["rows"], log["imu_idx"]

    F = len(t_cam)
    acc = np.zeros((F, n_imus, 3))
    gyro = np.zeros((F, n_imus, 3))
    angle = np.zeros((F, n_imus, 3))
    valid = np.zeros((F, n_imus), dtype=bool)

    for i in range(n_imus):
        sel = rows[imu_idx == i]
        if len(sel) == 0:
            continue
        t_pkt = sel[:, 0]
        # Index of the last packet at or before each frame; 0 means none yet.
        pos = np.searchsorted(t_pkt, t_cam, side="right")
        has = pos > 0
        take = np.clip(pos - 1, 0, len(sel) - 1)
        acc[:, i] = sel[take, ACC]
        gyro[:, i] = sel[take, GYRO]
        angle[:, i] = sel[take, ANGLE]
        valid[:, i] = has & ((t_cam - t_pkt[take]) <= max_age)

    return t_cam, acc, gyro, angle, valid