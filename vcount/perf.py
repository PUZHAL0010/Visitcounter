"""Performance monitoring module: tracks per-frame latency, throughput, CPU, and RSS memory."""
import time
from dataclasses import dataclass, field

import numpy as np
import psutil


@dataclass
class PerformanceMonitor:
    """Collects per-frame timing, stage counters, and process resource usage."""

    start_time: float = field(default_factory=time.perf_counter)
    latencies_ms: list[float] = field(default_factory=list)
    done_times_s: list[float] = field(default_factory=list)
    det_calls: int = 0
    mirror_calls: int = 0
    embed_calls: int = 0
    stage_ms: dict[str, list[float]] = field(
        default_factory=lambda: {"detection": [], "tracking": [], "recognition": [], "persistence": []}
    )
    _proc: psutil.Process = field(default_factory=psutil.Process, repr=False)

    def record_stage(self, stage: str, elapsed_s: float) -> None:
        if stage in self.stage_ms:
            self.stage_ms[stage].append(elapsed_s * 1000.0)

    def record_frame(self, read_time: float) -> float:
        """Record completion of one frame; returns latency in milliseconds."""
        now = time.perf_counter()
        lat_ms = (now - read_time) * 1000.0
        self.latencies_ms.append(lat_ms)
        self.done_times_s.append(now - self.start_time)
        return lat_ms

    def snapshot_resources(self) -> dict:
        """Return current RSS memory (MB) and cumulative CPU seconds."""
        try:
            rss_mb = self._proc.memory_info().rss / (1024 * 1024)
            cpu = self._proc.cpu_times()
            cpu_s = float(cpu.user + cpu.system)
        except psutil.Error:
            rss_mb, cpu_s = 0.0, 0.0
        return {"rss_mb": round(rss_mb, 2), "cpu_s": round(cpu_s, 2)}

    def summary(self, frames_read: int) -> dict:
        """Build the metrics.json-compatible summary dictionary."""
        wall = time.perf_counter() - self.start_time
        lat = np.array(self.latencies_ms, dtype=np.float64) if self.latencies_ms else np.zeros(1)
        stage_avg = {
            k: round(float(np.mean(v)), 2) if v else 0.0 for k, v in self.stage_ms.items()
        }
        return {
            "frames_read": frames_read,
            "frames_processed": len(self.latencies_ms),
            "wall_s": round(wall, 2),
            "fps": round(len(self.latencies_ms) / wall, 2) if wall > 0 else 0.0,
            "latency_ms_p50": round(float(np.percentile(lat, 50)), 1),
            "latency_ms_p95": round(float(np.percentile(lat, 95)), 1),
            "latency_ms_max": round(float(lat.max()), 1),
            "fps_by_tenth": fps_by_tenth(self.done_times_s),
            "stage_latency_ms": stage_avg,
        }


def fps_by_tenth(done: list[float]) -> list[float]:
    """Throughput over each tenth of the run (equal frame counts)."""
    if len(done) < 20:
        return []
    edges = np.linspace(0, len(done), 11).astype(int)
    t = np.concatenate([[0.0], done])
    return [round(float((b - a) / max(t[b] - t[a], 1e-9)), 2) for a, b in zip(edges[:-1], edges[1:])]
