#!/usr/bin/env python3
"""Check all six IMUs: rate, packet loss, and that each index moves the right sensor.

Move one sensor at a time and watch which row's angles change -- that is the
only way to verify the index -> segment mapping in settings.
"""
import sys
import time
from pathlib import Path
from multiprocessing import Manager, Lock, Event

SRC_ROOT = Path(__file__).resolve().parents[3] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np

from rtcosmik.config_loader import settings
from rtcosmik.sensor.sensor import IMUReceiverProcess

DURATION = 30.0
LOG = "/tmp/imu_check.npz"


def main():
    ports = list(settings.imu_ports)
    n = len(ports)

    manager = Manager()
    shared = manager.dict()
    lock = Lock()
    stop = Event()
    for i in range(n):
        shared[i] = {'data': {'acc': [0.0]*3, 'gyro': [0.0]*3, 'angle': [0.0]*3},
                     'timestamp': 0.0}

    proc = IMUReceiverProcess(ports, shared, lock, stop, record_path=LOG)
    proc.start()

    print(f"\n{'idx':>3} {'port':>5} {'segment':<16} {'age':>6} "
          f"{'roll':>8} {'pitch':>8} {'yaw':>8}")
    try:
        t0 = time.time()
        while time.time() - t0 < DURATION:
            time.sleep(1.0)
            now = time.time()
            print()
            for i in range(n):
                s = shared[i]
                age = now - s['timestamp']
                seg = settings.imu_segments[i] if i < len(settings.imu_segments) else "?"
                if s['timestamp'] == 0.0:
                    print(f"{i:>3} {ports[i]:>5} {seg:<16}  NO DATA")
                else:
                    r, p, y = s['data']['angle']
                    print(f"{i:>3} {ports[i]:>5} {seg:<16} {age:>6.2f} "
                          f"{r:>+8.2f} {p:>+8.2f} {y:>+8.2f}")
    except KeyboardInterrupt:
        pass

    stop.set()
    proc.join(timeout=10)

    d = np.load(LOG)
    t, idx = d["rows"][:, 0], d["imu_idx"]
    print(f"\n{'idx':>3} {'packets':>8} {'Hz':>7} {'max gap ms':>11}")
    for i in range(n):
        ti = t[idx == i]
        if len(ti) < 2:
            print(f"{i:>3} {len(ti):>8}   -- no data --")
            continue
        dt = np.diff(ti)
        print(f"{i:>3} {len(ti):>8} {1/np.median(dt):>7.1f} {dt.max()*1000:>11.0f}")


if __name__ == "__main__":
    main()