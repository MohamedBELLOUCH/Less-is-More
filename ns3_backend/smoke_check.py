"""Native packet smoke test; never generates a scenario or trains an agent.

Usage: python smoke_check.py --command-json '["/absolute/path/to/lim-wifi7"]'
The command may also be the Windows ``wsl ...`` argument array from the JSON.
"""
import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import queue
import subprocess
import sys
import threading


MANIFEST = """CONFIG 1 43 40 -82 -62 7 1200 0.5 2 46.75 0.1 4
AP 0 38 20 0 0
STA 0 20 1 0
EVENT 0 ACTIVE AP 0 1
EVENT 0 ACTIVE STA 0 1
EVENT 0 RATE 0 10
EVENT 200000000 MOVE 0 2 0
EVENT 350000000 ACTIVE AP 0 0
EVENT 450000000 ACTIVE AP 0 1
END
"""


def _process_options():
    options = {"encoding": "utf-8", "text": True, "errors": "replace"}
    if sys.platform == "win32":
        options["creationflags"] = subprocess.CREATE_NO_WINDOW
    return options


def _require(condition, description):
    if not condition:
        raise RuntimeError(description)


class Worker:
    """Read protocol messages with a deadline and bounded diagnostic history."""

    def __init__(self, command, timeout):
        self.timeout = timeout
        self.messages = queue.Queue()
        self.errors = deque(maxlen=40)
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, bufsize=1, **_process_options())
        self.readers = [
            threading.Thread(target=self._stdout, daemon=True),
            threading.Thread(target=self._stderr, daemon=True),
        ]
        for reader in self.readers:
            reader.start()

    def _stdout(self):
        try:
            for line in self.process.stdout:
                self.messages.put(line)
        finally:
            self.messages.put(None)

    def _stderr(self):
        for line in self.process.stderr:
            self.errors.append(line.rstrip())

    def exchange(self, request):
        try:
            self.process.stdin.write(request)
            self.process.stdin.flush()
            line = self.messages.get(timeout=self.timeout)
        except (BrokenPipeError, OSError, queue.Empty) as error:
            raise RuntimeError("Native worker stopped responding: " + self.diagnostics()) from error
        if line is None:
            raise RuntimeError("Native worker exited before its reply: " + self.diagnostics())
        try:
            return json.loads(line)
        except (ValueError, TypeError) as error:
            raise RuntimeError(f"Invalid native protocol reply: {line[:500]!r}") from error

    def diagnostics(self):
        return "\n".join(self.errors) or f"exit status {self.process.poll()}"

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write("CLOSE\n")
                self.process.stdin.flush()
                self.process.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait(timeout=5)
        for reader in self.readers:
            reader.join(timeout=1)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            if stream is not None:
                stream.close()


def _snapshot(value, expected_ns):
    _require(value.get("protocol") == 1, "Unexpected worker protocol")
    _require(value.get("time_ns") == expected_ns,
             f"Clock mismatch: expected {expected_ns} ns, got {value.get('time_ns')}")
    _require(value.get("ap_ids") == [0] and value.get("sta_ids") == [0],
             "Device identity or snapshot ordering changed")
    _require(len(value.get("links", [])) == 1, "Expected exactly one AP–STA link")
    link = value["links"][0]
    for field in ("rx_dbm", "sinr_db", "estimate_sinr_db"):
        _require(isinstance(link.get(field), (int, float)) and math.isfinite(link[field]),
                 f"Link {field} is missing or nonfinite")
    for field in ("delivered_bytes", "offered_bytes", "application_queue_bytes",
                  "application_dropped_bytes"):
        _require(len(value.get(field, [])) == 1 and value[field][0] >= 0,
                 f"Invalid {field} counter")
    _require(value["delivered_bytes"][0] <= value["offered_bytes"][0],
             "Delivered bytes exceed offered bytes")
    return value


def run_smoke_check(command, timeout=120):
    """Check real packets, clocks, movement, power cycling and reassociation."""
    _require(isinstance(command, list) and bool(command) and
             all(isinstance(part, str) and part for part in command),
             "command must be a nonempty JSON array of nonempty strings")
    _require(math.isfinite(timeout) and timeout > 0, "timeout must be positive and finite")
    result = subprocess.run(command + ["--self-check"], capture_output=True,
                            timeout=timeout, check=True, **_process_options())
    identity = json.loads(result.stdout)
    expected_hash = hashlib.sha256(
        (Path(__file__).resolve().parent / "cpp/lim-wifi7.cc").read_bytes()).hexdigest()
    _require(identity.get("protocol") == 1 and identity.get("ns3_version") == "3.45",
             "Worker is not the pinned ns-3.45 protocol")
    _require(identity.get("worker_sha256") == expected_hash,
             "Worker source hash differs; rebuild before testing")
    worker = Worker(command, timeout)
    snapshots = []
    try:
        snapshots.append(_snapshot(worker.exchange(MANIFEST), 0))
        _require(worker.exchange("SET 1 0 0\n").get("ok") is True,
                 "Association command was rejected")
        for timestamp in (70_750_000, 300_000_000, 400_000_000, 800_000_000):
            snapshots.append(_snapshot(worker.exchange(f"ADVANCE {timestamp}\n"), timestamp))
        before_off, while_off, after_on = snapshots[2:5]
        _require(before_off["actual_ap_ids"] == [0], "STA did not associate before AP shutdown")
        _require(before_off["delivered_bytes"][0] > 0, "No payload was delivered before AP shutdown")
        _require(before_off["links"][0]["measured"] and
                 before_off["links"][0]["sample_count"] > 0,
                 "No recent packet SINR trace before AP shutdown")
        _require(before_off["links"][0]["rx_dbm"] < snapshots[0]["links"][0]["rx_dbm"],
                 "Replayed movement did not reduce received power")
        _require(while_off["actual_ap_ids"] == [-1], "Inactive AP remained associated")
        _require(after_on["actual_ap_ids"] == [0], "STA failed to reassociate after AP resumed")
        _require(after_on["delivered_bytes"][0] > before_off["delivered_bytes"][0],
                 "Payload delivery did not resume after AP activation")
        _require(after_on["links"][0]["measured"], "Packet SINR did not resume after AP activation")
        _require(worker.exchange("SET 1 0 -1\n").get("ok") is True,
                 "Disassociation command was rejected")
        disconnected = _snapshot(worker.exchange("ADVANCE 810000000\n"), 810_000_000)
        snapshots.append(disconnected)
        _require(disconnected["actual_ap_ids"] == [-1], "Explicit disassociation was not reflected")
        _require(worker.exchange("SET 1 0 0\n").get("ok") is True,
                 "Reassociation command was rejected")
        last = _snapshot(worker.exchange("ADVANCE 1100000000\n"), 1_100_000_000)
        snapshots.append(last)
        _require(last["actual_ap_ids"] == [0], "STA failed to reassociate after explicit disconnect")
        _require(last["delivered_bytes"][0] > disconnected["delivered_bytes"][0],
                 "Payload delivery did not resume after explicit reassociation")
        _require(last["links"][0]["measured"], "Final packet SINR is not measured")
        summary = {
            "status": "passed", "ns3_version": "3.45", "protocol": 1,
            "worker_sha256": expected_hash,
            "checks": ["exact_response_clock", "payload_delivery", "packet_sinr",
                       "mobility_replay", "ap_off_on", "explicit_reassociation"],
            "decision_time_ns": 70_750_000,
            "simulated_time_s": 1.1,
            "delivered_bytes": last["delivered_bytes"][0],
            "offered_bytes": last["offered_bytes"][0],
            "packet_sinr_samples": last["links"][0]["sample_count"],
            "last_sinr_db": last["links"][0]["sinr_db"],
            "snapshot_count": len(snapshots),
        }
    except BaseException as error:
        worker.close()
        if not isinstance(error, Exception):
            raise
        details = worker.diagnostics()
        raise RuntimeError(f"{error}\nWorker diagnostics: {details}") from error
    else:
        worker.close()
        _require(worker.process.returncode == 0,
                 f"Worker did not exit cleanly: {worker.diagnostics()}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--command-json", required=True,
                        help="Worker command as a JSON array; shell strings are not accepted")
    parser.add_argument("--timeout", type=float, default=120,
                        help="Maximum seconds per native reply (default: 120)")
    args = parser.parse_args()
    try:
        summary = run_smoke_check(json.loads(args.command_json), args.timeout)
    except Exception as error:
        print(json.dumps({"status": "failed", "error": str(error)}), file=sys.stderr)
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
