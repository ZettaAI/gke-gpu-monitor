#!/usr/bin/env python3
"""
Monitor GPU node pools in a GKE cluster.

Usage:
    python3 monitor_gpu_cluster.py --project zetta-research --region us-east1 --cluster zutils-x3

Requires:
    pip install google-cloud-container google-auth kubernetes
"""

import argparse
import base64
import os
import sys
import tempfile
import time
from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# Dependency check
# ---------------------------------------------------------------------------
_MISSING = []
for _pkg, _mod in [
    ("google-cloud-container", "google.cloud.container_v1"),
    ("google-auth", "google.auth"),
    ("kubernetes", "kubernetes"),
]:
    try:
        __import__(_mod.split(".")[0])
    except ImportError:
        _MISSING.append(_pkg)

if _MISSING:
    print("Missing dependencies. Install with:")
    print(f"  pip install {' '.join(_MISSING)}")
    sys.exit(1)

from google.cloud import container_v1
import google.auth
import google.auth.transport.requests
from kubernetes import client as k8s


# ---------------------------------------------------------------------------
# Connection helpers
# ---------------------------------------------------------------------------

def connect(project: str, location: str, cluster_name: str):
    """Return (gcp_client, cluster, k8s_cfg, creds, ca_path)."""
    gcp = container_v1.ClusterManagerClient()
    cluster = gcp.get_cluster(
        name=f"projects/{project}/locations/{location}/clusters/{cluster_name}"
    )

    creds, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    creds.refresh(google.auth.transport.requests.Request())

    ca_bytes = base64.b64decode(cluster.master_auth.cluster_ca_certificate)
    ca_file = tempfile.NamedTemporaryFile(delete=False, suffix=".crt")
    ca_file.write(ca_bytes)
    ca_file.close()

    cfg = k8s.Configuration()
    cfg.host = f"https://{cluster.endpoint}"
    cfg.ssl_ca_cert = ca_file.name
    cfg.api_key = {"authorization": f"Bearer {creds.token}"}

    return gcp, cluster, cfg, creds, ca_file.name


def ensure_fresh_token(cfg: k8s.Configuration, creds):
    """Refresh OAuth token if it's expired or close to expiry."""
    if not creds.valid:
        creds.refresh(google.auth.transport.requests.Request())
        cfg.api_key = {"authorization": f"Bearer {creds.token}"}


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------

def fetch_cluster(gcp, project: str, location: str, cluster_name: str):
    return gcp.get_cluster(
        name=f"projects/{project}/locations/{location}/clusters/{cluster_name}"
    )


def gpu_node_pools(cluster):
    """Node pools that have at least one GPU accelerator type configured."""
    return [np for np in cluster.node_pools if np.config.accelerators]


def cpu_node_pools(cluster):
    """Node pools with no GPU accelerators."""
    return [np for np in cluster.node_pools if not np.config.accelerators]


def fetch_nodes_by_pool(cfg: k8s.Configuration) -> dict:
    """Map of pool_name -> list of node objects."""
    with k8s.ApiClient(cfg) as api:
        nodes = k8s.CoreV1Api(api).list_node().items
    result = {}
    for node in nodes:
        pool = (node.metadata.labels or {}).get("cloud.google.com/gke-nodepool", "unknown")
        result.setdefault(pool, []).append(node)
    return result


def fetch_pending_gpu_pods(cfg: k8s.Configuration) -> list:
    """Pods that are Pending and request at least one GPU."""
    with k8s.ApiClient(cfg) as api:
        pods = k8s.CoreV1Api(api).list_pod_for_all_namespaces(
            field_selector="status.phase=Pending"
        ).items

    result = []
    for pod in pods:
        for container in (pod.spec.containers or []):
            requests = (container.resources.requests or {}) if container.resources else {}
            limits = (container.resources.limits or {}) if container.resources else {}
            gpu_req = int(requests.get("nvidia.com/gpu", 0) or limits.get("nvidia.com/gpu", 0))
            if gpu_req > 0:
                result.append((pod, gpu_req))
                break
    return result


def fetch_pending_cpu_pods(cfg: k8s.Configuration) -> list:
    """Pods that are Pending and request no GPUs (CPU-only workloads)."""
    with k8s.ApiClient(cfg) as api:
        pods = k8s.CoreV1Api(api).list_pod_for_all_namespaces(
            field_selector="status.phase=Pending"
        ).items

    result = []
    for pod in pods:
        has_gpu = False
        for container in (pod.spec.containers or []):
            requests = (container.resources.requests or {}) if container.resources else {}
            limits = (container.resources.limits or {}) if container.resources else {}
            if int(requests.get("nvidia.com/gpu", 0) or limits.get("nvidia.com/gpu", 0)) > 0:
                has_gpu = True
                break
        if not has_gpu:
            result.append(pod)
    return result


def fetch_autoscaler_status(cfg: k8s.Configuration) -> str:
    """Content of cluster-autoscaler-status ConfigMap in kube-system."""
    with k8s.ApiClient(cfg) as api:
        try:
            cm = k8s.CoreV1Api(api).read_namespaced_config_map(
                name="cluster-autoscaler-status", namespace="kube-system"
            )
            return (cm.data or {}).get("status", "")
        except k8s.ApiException:
            return ""


def fetch_autoscaler_events(cfg: k8s.Configuration, window_minutes: int = 15) -> list:
    """Recent events from cluster-autoscaler, newest first."""
    with k8s.ApiClient(cfg) as api:
        try:
            events = k8s.CoreV1Api(api).list_event_for_all_namespaces(
                field_selector="reportingComponent=cluster-autoscaler"
            ).items
        except k8s.ApiException:
            try:
                # Older clusters report via source.component
                events = k8s.CoreV1Api(api).list_event_for_all_namespaces(
                    field_selector="source.component=cluster-autoscaler"
                ).items
            except k8s.ApiException:
                return []

    cutoff = window_minutes * 60
    now = datetime.now(timezone.utc)
    relevant = []
    for evt in events:
        ts = evt.last_timestamp or evt.event_time
        if ts:
            if hasattr(ts, "replace"):
                ts = ts.replace(tzinfo=timezone.utc)
            age = (now - ts).total_seconds()
            if age <= cutoff:
                relevant.append((age, evt))

    return [evt for _, evt in sorted(relevant, key=lambda x: x[0])]


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

RESET   = "\033[0m"
BOLD    = "\033[1m"
RED     = "\033[31m"
YELLOW  = "\033[33m"
GREEN   = "\033[32m"
CYAN    = "\033[36m"
DIM     = "\033[2m"


def colored(text: str, *codes: str) -> str:
    return "".join(codes) + text + RESET


def fmt_age(seconds: float) -> str:
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def node_ready(node) -> bool:
    for cond in node.status.conditions or []:
        if cond.type == "Ready":
            return cond.status == "True"
    return False


def node_gpus(node) -> int:
    cap = node.status.capacity or {}
    return int(cap.get("nvidia.com/gpu", 0))


def node_ready_cond(node):
    for cond in node.status.conditions or []:
        if cond.type == "Ready":
            return cond
    return None


def pool_status_str(np) -> str:
    try:
        return container_v1.NodePool.Status(np.status).name
    except Exception:
        return str(np.status)


RESOURCE_EXHAUSTION_KEYWORDS = [
    "ZONE_RESOURCE_POOL_EXHAUSTED",
    "RESOURCE_POOL_EXHAUSTED",
    "stockout",
    "insufficient quota",
    "quota exceeded",
    "no capacity",
]


def has_resource_exhaustion(text: str) -> bool:
    lower = text.lower()
    return any(kw.lower() in lower for kw in RESOURCE_EXHAUSTION_KEYWORDS)


def update_zone_failures(events: list, zone_failures: dict) -> None:
    """
    Scan events for FailedScaleUp messages and persist the latest per zone.
    zone_failures is mutated in place: {zone: (timestamp, message)}.
    """
    import re
    for evt in events:
        if (evt.reason or "").lower() != "failedscaleup":
            continue
        msg = evt.message or ""
        ts = evt.last_timestamp or evt.event_time
        if ts and hasattr(ts, "replace"):
            ts = ts.replace(tzinfo=timezone.utc)
        for zone in re.findall(r"zones?\s+([\w-]+)", msg):
            existing_ts, _ = zone_failures.get(zone, (None, None))
            if ts and (existing_ts is None or ts >= existing_ts):
                zone_failures[zone] = (ts, msg)


def parse_scaleup_target(events: list) -> dict:
    """
    Extract per-pool scale-up targets from TriggeredScaleUp events.
    Returns {pool_name: target_size}.
    """
    import re
    targets = {}
    for evt in events:
        if (evt.reason or "").lower() in ("triggeredscaleup", "scaleup"):
            msg = evt.message or ""
            # e.g. "pod triggered scale-up: [{pool/group 2->5 (max: 8)}]"
            for m in re.finditer(r"(\S+)\s+(\d+)->(\d+)", msg):
                pool_fragment, _, target = m.group(1), m.group(2), m.group(3)
                # Use the last path component as pool key
                pool_key = pool_fragment.split("/")[-1]
                targets[pool_key] = int(target)
    return targets


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render(
    project: str,
    location: str,
    cluster_name: str,
    cluster,
    nodes_by_pool: dict,
    pending_pods,           # list of (pod, gpu_count) for GPU mode; list of pod for CPU mode
    autoscaler_status: str,
    events: list,
    zone_failures: dict,
    interval: int,
    cpu_mode: bool = False,
) -> str:
    lines = []
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    now_utc = datetime.now(timezone.utc)

    mode_label = "CPU" if cpu_mode else "GPU"
    lines.append(colored(
        f"{mode_label} Node Monitor  —  {project} / {location} / {cluster_name}  [{now_str}]",
        BOLD,
    ))
    lines.append("=" * 80)

    pools = cpu_node_pools(cluster) if cpu_mode else gpu_node_pools(cluster)
    if not pools:
        lines.append(colored(f"No {mode_label} node pools found in this cluster.", YELLOW))
        return "\n".join(lines)

    scale_targets = parse_scaleup_target(events)

    for np in pools:
        cfg_np = np.config
        accel = cfg_np.accelerators[0] if cfg_np.accelerators else None
        gpu_type = accel.accelerator_type if accel else None
        gpu_per_node = int(accel.accelerator_count) if accel else 0
        machine = cfg_np.machine_type

        has_autoscale = np.autoscaling and np.autoscaling.enabled
        min_n = np.autoscaling.min_node_count if has_autoscale else "—"
        max_n = np.autoscaling.max_node_count if has_autoscale else "—"

        nodes = nodes_by_pool.get(np.name, [])
        ready_nodes = [n for n in nodes if node_ready(n)]
        not_ready_nodes = [n for n in nodes if not node_ready(n)]
        total_gpus = sum(node_gpus(n) for n in ready_nodes)

        status = pool_status_str(np)
        status_color = GREEN if status == "RUNNING" else YELLOW if "PROVISION" in status else RED

        # Scale-up target: look for pool name fragment match in scale_targets
        target = next(
            (v for k, v in scale_targets.items() if k in np.name or np.name in k),
            None,
        )

        lines.append("")
        lines.append(colored(f"  Node Pool: {np.name}", BOLD, CYAN))
        lines.append(
            f"    Nodes    : {len(nodes)} provisioned  "
            + colored(f"{len(ready_nodes)} Ready", GREEN)
            + "  "
            + (colored(f"{len(not_ready_nodes)} NotReady", RED) if not_ready_nodes else "0 NotReady")
        )
        zones: dict = {}
        for node in nodes:
            zone = (node.metadata.labels or {}).get(
                "topology.kubernetes.io/zone",
                (node.metadata.labels or {}).get("failure-domain.beta.kubernetes.io/zone", "unknown"),
            )
            zones.setdefault(zone, {"ready": 0, "not_ready": 0})
            if node_ready(node):
                zones[zone]["ready"] += 1
            else:
                zones[zone]["not_ready"] += 1
        for zone, counts in sorted(zones.items()):
            nr = counts["not_ready"]
            lines.append(
                f"      {zone}: {counts['ready'] + nr} provisioned  "
                + colored(f"{counts['ready']} Ready", GREEN)
                + "  "
                + (colored(f"{nr} NotReady", RED) if nr else "0 NotReady")
            )

    # ---------------------------------------------------------------------------
    # Autoscaler status
    # ---------------------------------------------------------------------------
    lines.append("")
    lines.append("-" * 80)
    lines.append(colored("Cluster Autoscaler Status:", BOLD))

    if autoscaler_status:
        exhaustion_found = False
        for line in autoscaler_status.splitlines():
            s = line.strip()
            if not s:
                continue
            if any(kw in s for kw in ["Health:", "ScaleUp:", "ScaleDown:", "LastActivity:", "LastProbeTime"]):
                if has_resource_exhaustion(s):
                    lines.append(colored(f"  {s}", RED))
                    exhaustion_found = True
                elif "InProgress" in s or "Backoff" in s:
                    lines.append(colored(f"  {s}", YELLOW))
                elif "Healthy" in s or "NoActivity" in s:
                    lines.append(colored(f"  {s}", GREEN))
                else:
                    lines.append(f"  {s}")
        if exhaustion_found:
            lines.append(colored(
                "  ⚠  RESOURCE EXHAUSTION — GCP lacks capacity in this zone/region",
                BOLD, RED,
            ))
    else:
        lines.append(colored("  (cluster-autoscaler-status ConfigMap not available)", DIM))

    # ---------------------------------------------------------------------------
    # Recent autoscaler events
    # ---------------------------------------------------------------------------
    lines.append("")
    lines.append(colored("Recent Autoscaler Events (last 15 min):", BOLD))
    if events:
        for evt in events[:8]:
            ts = evt.last_timestamp or evt.event_time
            if ts:
                if hasattr(ts, "replace"):
                    ts = ts.replace(tzinfo=timezone.utc)
                age = (now_utc - ts).total_seconds()
                age_str = fmt_age(age)
            else:
                age_str = "?"
            reason = evt.reason or ""
            msg = (evt.message or "")[:130]
            exhaustion = has_resource_exhaustion(msg)
            line = f"  [{age_str}] {colored(reason, YELLOW)}: {msg}"
            lines.append(colored(line, RED) if exhaustion else line)
            if exhaustion:
                lines.append(colored("         ^ GCP resource exhaustion / no available capacity", RED, BOLD))
    else:
        lines.append(colored("  No recent events.", DIM))

    # ---------------------------------------------------------------------------
    # Pending pods
    # ---------------------------------------------------------------------------
    lines.append("")
    if cpu_mode:
        lines.append(colored("Pending CPU Pods (driving scale-up):", BOLD))
        default_pods = [p for p in pending_pods if p.metadata.namespace == "default"]
        if default_pods:
            lines.append(f"  {len(default_pods)} pods waiting")
            for pod in default_pods[:10]:
                unschedulable = ""
                for cond in (pod.status.conditions or []):
                    if cond.type == "PodScheduled" and cond.status == "False":
                        unschedulable = f"  → {(cond.message or '')[:80]}"
                        break
                lines.append(f"  {pod.metadata.name}" + colored(unschedulable, DIM))
            if len(default_pods) > 10:
                lines.append(colored(f"  ... and {len(default_pods) - 10} more", DIM))
        else:
            lines.append(colored("  None.", DIM))
    else:
        lines.append(colored("Pending GPU Pods (driving scale-up):", BOLD))
        default_pods = [(pod, g) for pod, g in pending_pods if pod.metadata.namespace == "default"]
        if default_pods:
            total_pending_gpus = sum(g for _, g in default_pods)
            lines.append(f"  {len(default_pods)} pods waiting  ({total_pending_gpus} GPUs requested)")
            for pod, gpu_req in default_pods[:10]:
                unschedulable = ""
                for cond in (pod.status.conditions or []):
                    if cond.type == "PodScheduled" and cond.status == "False":
                        unschedulable = f"  → {(cond.message or '')[:80]}"
                        break
                lines.append(f"  {pod.metadata.name}  ({gpu_req} GPU)" + colored(unschedulable, DIM))
            if len(default_pods) > 10:
                lines.append(colored(f"  ... and {len(default_pods) - 10} more", DIM))
        else:
            lines.append(colored("  None.", DIM))

    # ---------------------------------------------------------------------------
    # Persistent zone failures
    # ---------------------------------------------------------------------------
    lines.append("")
    lines.append(colored("Last FailedScaleUp per Zone (persistent):", BOLD))
    if zone_failures:
        for zone, (ts, msg) in sorted(zone_failures.items()):
            age_str = fmt_age((now_utc - ts).total_seconds()) if ts else "?"
            lines.append(colored(f"  [{age_str} ago] {zone}: {msg}", RED))
    else:
        lines.append(colored("  None recorded.", DIM))

    lines.append("")
    lines.append(colored(f"Refreshing every {interval}s  —  Ctrl+C to stop", DIM))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Monitor GPU node pools in a GKE cluster (refreshes every 10s)."
    )
    parser.add_argument("--project",  required=True, help="GCP project ID")
    parser.add_argument("--region",   required=True, help="GKE location: region (us-east1) or zone (us-east1-b)")
    parser.add_argument("--cluster",  required=True, help="GKE cluster name")
    parser.add_argument("--interval", type=int, default=10, help="Refresh interval in seconds (default: 10)")
    parser.add_argument("--cpu",      action="store_true", help="Show CPU node pools instead of GPU node pools")
    args = parser.parse_args()

    print(f"Connecting to {args.cluster} in {args.project}/{args.region} …")

    try:
        gcp, cluster, cfg, creds, ca_path = connect(args.project, args.region, args.cluster)
    except Exception as exc:
        print(f"Failed to connect: {exc}")
        print("Make sure you have run: gcloud auth application-default login")
        sys.exit(1)

    zone_failures: dict = {}

    try:
        while True:
            try:
                ensure_fresh_token(cfg, creds)

                cluster = fetch_cluster(gcp, args.project, args.region, args.cluster)
                nodes_by_pool     = fetch_nodes_by_pool(cfg)
                pending_pods      = fetch_pending_cpu_pods(cfg) if args.cpu else fetch_pending_gpu_pods(cfg)
                autoscaler_status = fetch_autoscaler_status(cfg)
                events            = fetch_autoscaler_events(cfg)

                update_zone_failures(events, zone_failures)

                output = render(
                    args.project, args.region, args.cluster,
                    cluster, nodes_by_pool, pending_pods,
                    autoscaler_status, events,
                    zone_failures,
                    args.interval,
                    cpu_mode=args.cpu,
                )

                print(output)

            except k8s.ApiException as exc:
                print(colored(f"Kubernetes API error: {exc.status} {exc.reason}", RED))
                print("Retrying …")
            except Exception as exc:
                print(colored(f"Error: {exc}", RED))
                print("Retrying …")

            time.sleep(args.interval)

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        try:
            os.unlink(ca_path)
        except OSError:
            pass


if __name__ == "__main__":
    main()
