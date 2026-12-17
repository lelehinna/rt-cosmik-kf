import socket
import struct
import signal
import threading
import time
from multiprocessing import Process, Lock

import numpy as np


def parse_wt901_packet(data, imu_state):
    """
    Parse a 54-byte WT901WIFI UDP packet.

      [0-11]  Device name (12-byte ASCII, starts with 'WT')
      [12-19] Timestamp
      [20-25] AccX, AccY, AccZ     (int16 LE, /32768 * 16 * 9.81  m/s^2)
      [26-31] GyroX, GyroY, GyroZ  (int16 LE, /32768 * 2000  deg/s)
      [32-37] MagX, MagY, MagZ
      [38-43] AngleX, AngleY, AngleZ (int16 LE, /32768 * 180  deg)
    """
    if len(data) < 54:
        return False
    if data[0] != 87 or data[1] != 84:  # 'WT'
        return False
    try:
        acc_vals = struct.unpack('<hhh', data[20:26])
        gyro_vals = struct.unpack('<hhh', data[26:32])
        angle_vals = struct.unpack('<hhh', data[38:44])
        imu_state['acc'] = [v / 32768.0 * 16.0 * 9.81 for v in acc_vals]
        imu_state['gyro'] = [v / 32768.0 * 2000.0 for v in gyro_vals]
        imu_state['angle'] = [v / 32768.0 * 180.0 for v in angle_vals]
        return True
    except Exception:
        return False


class IMUReceiverProcess(Process):
    """One UDP listener thread per IMU, pushing the latest packet to a shared dict.

    With ``record_path`` set, EVERY received packet is also kept and written out
    on shutdown. Not a 40 Hz sample of the shared dict: the sensors do not send
    in step with the cameras, so sampling both drops packets and repeats others,
    irreversibly. The full log is a superset -- an offline replay can reproduce
    the online zero-order-hold behaviour from it, but not the other way round.
    """

    def __init__(self, ports: list, shared_imu_dict: dict, lock: Lock, stop_event,
                 record_path: str = None):
        super().__init__()
        self.ports = list(ports)
        self.shared_imu_dict = shared_imu_dict
        self.lock = lock
        self.stop_event = stop_event
        self.record_path = record_path

    def _udp_listener_worker(self, port: int, sensor_idx: int, records):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(('0.0.0.0', port))
            sock.settimeout(0.5)
            print(f"[IMU Thread] port {port} -> sensor index {sensor_idx}")
        except Exception as e:
            print(f"[IMU Thread] Failed to bind port {port}: {e}")
            return

        local_state = {'acc': [0.0] * 3, 'gyro': [0.0] * 3, 'angle': [0.0] * 3}
        n_ok = n_bad = 0

        while not self.stop_event.is_set():
            try:
                data, _addr = sock.recvfrom(1024)
                if not data:
                    continue
                if not parse_wt901_packet(data, local_state):
                    n_bad += 1
                    continue
                n_ok += 1
                t_recv = time.time()
                with self.lock:
                    self.shared_imu_dict[sensor_idx] = {
                        'data': local_state.copy(), 'timestamp': t_recv}
                if records is not None:
                    records.append((t_recv, *local_state['acc'],
                                    *local_state['gyro'], *local_state['angle']))
            except socket.timeout:
                continue
            except Exception as e:
                print(f"[IMU Thread Error] port {port}: {e}")

        sock.close()
        print(f"[IMU Thread] port {port} closed ({n_ok} packets, {n_bad} malformed)")

    def run(self):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        n = len(self.ports)
        records = {i: [] for i in range(n)} if self.record_path else None

        threads = []
        for idx, port in enumerate(self.ports):
            t = threading.Thread(
                target=self._udp_listener_worker,
                args=(port, idx, None if records is None else records[idx]),
                daemon=True)
            t.start()
            threads.append(t)

        try:
            while not self.stop_event.is_set():
                time.sleep(0.1)
        finally:
            for t in threads:
                t.join(timeout=2)
            if records is not None:
                self._save(records)
            print("[IMU Process] terminated.")

    def _save(self, records):
        """Flat log: one row per packet, with its sensor index alongside.

        Flat rather than one array per sensor because the packet counts differ
        between sensors -- a rectangular array would need padding, and padding
        is indistinguishable from a real reading.
        """
        rows, idxs = [], []
        for idx, packets in records.items():
            for packet in packets:
                rows.append(packet)
                idxs.append(idx)
        if not rows:
            print("[IMU Process] no packets received, nothing written")
            return
        order = np.argsort([r[0] for r in rows])
        np.savez_compressed(
            self.record_path,
            # (n, 10): t_recv, acc(3), gyro(3), angle(3) -- raw sensor units
            rows=np.asarray(rows, dtype=np.float64)[order],
            imu_idx=np.asarray(idxs, dtype=np.int64)[order],
            ports=np.asarray(self.ports, dtype=np.int64))
        counts = {i: len(p) for i, p in records.items()}
        print(f"[IMU Process] wrote {len(rows)} packets -> {self.record_path}")
        print(f"[IMU Process] per-sensor counts: {counts}")