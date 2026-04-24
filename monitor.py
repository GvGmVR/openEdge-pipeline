import os
import time
import psutil
import threading
from typing import Optional, Dict, Any
from supabase import create_client, Client

class TrackContext:
    """The lightweight context manager returned by Monitor.track()"""
    def __init__(self, monitor):
        self.monitor = monitor
        self.start_time = 0.0

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Calculate latency in milliseconds
        latency_ms = (time.perf_counter() - self.start_time) * 1000.0
        
        # We track total process memory (RSS) instead of delta, 
        # as delta is affected by Python's Garbage Collection.
        current_mem_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
        
        # Pass to the aggregator
        self.monitor._record(latency_ms, current_mem_mb, error=exc_val)

class Monitor:
    def __init__(
        self, 
        api_key: str, 
        model_id: str, 
        variant_id: str, 
        expected_latency_ms: float, 
        expected_memory_mb: float,
        device_id: str = "edge_device_01",
        batch_size: int = 50  # Send telemetry every 50 inferences
    ):
        """
        api_key acts as the Organization ID in this MVP architecture.
        """
        url: str = os.environ.get("SUPABASE_URL")
        key: str = os.environ.get("SUPABASE_KEY")
        
        if not url or not key:
            raise ValueError("SUPABASE_URL and SUPABASE_KEY must be set in environment.")
            
        self.supabase: Client = create_client(url, key)
        self.org_id = api_key
        
        self.model_id = model_id
        self.variant_id = variant_id
        self.device_id = device_id
        
        self.expected_latency = expected_latency_ms
        self.expected_memory = expected_memory_mb
        
        self.batch_size = batch_size
        
        # Aggregation state
        self._lock = threading.Lock()
        self._count = 0
        self._sum_latency = 0.0
        self._peak_memory = 0.0

    def track(self):
        """Yields a context manager to wrap the inference call."""
        return TrackContext(self)

    def _record(self, latency_ms: float, memory_mb: float, error: Optional[BaseException]):
        """Aggregates metrics locally. Triggers background upload if batch size reached."""
        with self._lock:
            self._count += 1
            self._sum_latency += latency_ms
            if memory_mb > self._peak_memory:
                self._peak_memory = memory_mb
                
            current_count = self._count

        # Check if it's an error/crash or if we hit the batch limit
        if error or current_count >= self.batch_size:
            self._dispatch_background_upload(error)

    def _dispatch_background_upload(self, error: Optional[BaseException]):
        """Spawns a background thread so cloud latency doesn't block edge inference."""
        with self._lock:
            # Snap data and reset
            avg_latency = self._sum_latency / max(self._count, 1)
            peak_memory = self._peak_memory
            cpu_usage = psutil.cpu_percent()
            
            self._count = 0
            self._sum_latency = 0.0
            self._peak_memory = 0.0

        # Run upload in Daemon thread
        thread = threading.Thread(
            target=self._analyze_and_upload, 
            args=(avg_latency, peak_memory, cpu_usage, error),
            daemon=True
        )
        thread.start()

    def _analyze_and_upload(self, avg_latency: float, peak_memory: float, cpu_usage: float, error: Optional[BaseException]):
        """The Drift Detection & Logging Engine (Runs asynchronously)"""
        try:
            latency_drift = (avg_latency - self.expected_latency) / max(self.expected_latency, 1.0)
            memory_drift = (peak_memory - self.expected_memory) / max(self.expected_memory, 1.0)
            
            # Drift Thresholds: >20% latency, >15% memory
            is_drifting = latency_drift > 0.20 or memory_drift > 0.15
            
            # 1. Log to Runtime Telemetry
            self.supabase.table("runtime_telemetry").insert({
                "organization_id": self.org_id,
                "model_id": self.model_id if len(self.model_id) == 36 else None, # UUID check
                "variant_id": self.variant_id,
                "device_id": self.device_id,
                "avg_latency_ms": round(avg_latency, 2),
                "peak_memory_mb": round(peak_memory, 2),
                "cpu_usage_pct": round(cpu_usage, 2),
                "latency_drift_pct": round(latency_drift * 100, 2),
                "memory_drift_pct": round(memory_drift * 100, 2),
                "is_drifting": is_drifting
            }).execute()

            # 2. Trigger Decision Loop / Alerts
            if error:
                self._trigger_alert("CRASH", "HIGH", f"Model threw exception: {str(error)}", "Rollback to baseline immediately.")
            elif is_drifting:
                if latency_drift > 0.20:
                    self._trigger_alert("LATENCY", "MEDIUM", f"Latency degraded by {latency_drift*100:.1f}%. Avg: {avg_latency:.1f}ms", "Run Variant Explorer -> INT8")
                if memory_drift > 0.15:
                    self._trigger_alert("MEMORY", "HIGH", f"Memory swelled by {memory_drift*100:.1f}%. Peak: {peak_memory:.1f}MB", "Reduce batch size or lower input resolution.")

        except Exception as e:
            # Silent fail on edge device to prevent crashing the user's application
            pass 

    def _trigger_alert(self, alert_type: str, severity: str, message: str, action: str):
        """Pushes an alert to the organization's dashboard."""
        self.supabase.table("alerts").insert({
            "organization_id": self.org_id,
            "model_id": self.model_id if len(self.model_id) == 36 else None,
            "variant_id": self.variant_id,
            "device_id": self.device_id,
            "alert_type": alert_type,
            "severity": severity,
            "message": message,
            "suggested_action": action
        }).execute()