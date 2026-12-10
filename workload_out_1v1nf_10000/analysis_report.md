# Workload analysis report — scenario `q1_balanced`

- Topology: `/home/shieldx/Documents/project_backup/project/CloudSimSDN/lavp_topology/virtualv2/virtual-sfc-1vnf.json` (1 policies, link section ignored by design)
- Horizon: 10000 s | window: 1.0 s | seed: 42 (fully reproducible)
- Total requests: 556292
- Overload threshold: 100% of capacity | overload episodes: 0

## CPU utilization per endpoint VM

| VM | capacity (MIPS) | mean | peak | overload time |
|---|---:|---:|---:|---:|
| client-01 | 5,000,000 | 0.170 | 0.341 | 0.0% |
| web-server-01 | 10,000,000 | 0.170 | 0.405 | 0.0% |

## Bandwidth utilization per end-to-end flow

| Flow | capacity | mean | peak | overload time |
|---|---:|---:|---:|---:|
| http | 3,000,000 | 0.170 | 0.334 | 0.0% |

## SFC traversal load per VNF (derived from policies)

| VNF | mean (x node BW) | peak (x node BW) |
|---|---:|---:|
| fw-01 | 0.170 | 0.334 |

## Generated figures

- `01_cpu_intensity.png`
- `02_bw_intensity.png`
- `03_arrival_rate.png`
- `04_interarrival_hist.png`
- `05_ecdf_cpu.png`
- `06_ecdf_bw.png`
- `07_heatmap_cpu.png`
- `08_heatmap_bw.png`
- `09_heatmap_vnf_traversal.png`
- `10_mean_peak_summary.png`

## Interpretation notes

- CPU utilization is measured at flow endpoints (source/destination VMs);
  intermediate VNF processing is decided by the SDN/NFV runtime, so the
  workload carries end-to-end traffic only (the `link` field names the flow).
- Bandwidth utilization is measured against each policy's declared
  `bandwidth` capacity (the end-to-end pipe), not against any physical link.
- VNF traversal load is an *offered* load derived by mapping each flow
  onto the VNFs listed in its SFC policy; it bounds what the placer
  must handle at runtime. Traversal above 1x node bandwidth signals
  that the runtime must scale out / replicate those VNF instances.
