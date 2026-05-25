# gke-gpu-monitor

Terminal dashboard for monitoring GPU (and CPU) node pools in a GKE cluster.

Refreshes on a configurable interval and shows:

- Per-pool and per-zone node counts (Ready / NotReady)
- Cluster autoscaler status — highlights resource exhaustion / stockouts
- Recent autoscaler events (last 15 min)
- Pending pods waiting on GPU/CPU capacity
- Persistent history of `FailedScaleUp` events per zone

## Requirements

```
pip install google-cloud-container google-auth kubernetes
```

Application Default Credentials must be configured:

```
gcloud auth application-default login
```

## Usage

```
python3 monitor_gpu_cluster.py --project <PROJECT> --region <REGION> --cluster <CLUSTER>
```

Monitor CPU node pools instead:

```
python3 monitor_gpu_cluster.py --project <PROJECT> --region <REGION> --cluster <CLUSTER> --cpu
```

| Flag | Default | Description |
|---|---|---|
| `--project` | required | GCP project ID |
| `--region` | required | GKE region or zone (e.g. `us-east1`, `us-east1-b`) |
| `--cluster` | required | GKE cluster name |
| `--interval` | `10` | Refresh interval in seconds |
| `--cpu` | off | Monitor CPU node pools instead of GPU |

## Example

```
python3 monitor_gpu_cluster.py --project zetta-research --region us-east1 --cluster zutils-x3
```
