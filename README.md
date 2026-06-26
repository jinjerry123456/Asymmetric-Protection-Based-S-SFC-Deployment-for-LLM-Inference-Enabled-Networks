# SFC Reliability and Security-Aware Placement Algorithms

This repository contains Python implementations and experiments for service function chain (SFC) placement in NFV networks. The project compares a near-source greedy placement algorithm with a random layered-graph baseline under different topology sizes, node degrees, service-function counts, and security thresholds.

该项目用于研究 NFV 场景下的服务功能链（Service Function Chain, SFC）部署问题。代码实现了面向安全等级、资源消耗和主备链路不相交约束的 SFC 放置算法，并提供了多组实验脚本用于对比运行时间、成本和安全等级等指标。

## Features

- Near-source SFC placement algorithm for primary and backup service chains.
- Random layered-graph baseline algorithm for comparison.
- Node-disjoint primary/backup path construction, excluding source and destination nodes.
- Built-in network topology, service function, vendor security distribution, CPU, and bandwidth configuration.
- Experiment scripts for topology size, topology degree, service-function count, and security threshold sensitivity analysis.
- CSV and chart output support for reproducible comparison results.

## Project Structure

```text
.
├── chainandnode_near_source_algorithm.py   # Main near-source SFC placement algorithm
├── benchmark_random_layered_algorithm.py   # Random layered-graph baseline algorithm
├── data_config.py                          # Topologies, SF data, node resources, and experiment constants
├── Size_topology_compare_algorithms.py     # Compare algorithms across topology sizes
├── Degree_compare_algorithms.py            # Compare algorithms across topology degrees
├── SF_count_compare_algorithms.py          # Compare algorithms across SF counts
├── SeLR_compare_algorithms.py              # Compare algorithms across security thresholds
├── check_security_level.py                 # Utility for inspecting SF security levels
├── wirte_into_excel.py                     # Excel export utilities; filename kept for compatibility
├── performance/
│   ├── degree_performance.py               # Detailed degree experiment
│   ├── SF_count_performance.py             # Detailed SF-count experiment
│   └── theta_performance.py                # Detailed security-threshold experiment
├── combine_result/                         # Example CSV outputs from previous experiments
├── requirements.txt                        # Python dependencies
└── .gitignore                              # Files excluded from Git
```

## Algorithm Overview

The project models an NFV network as an adjacency matrix. Each node has CPU capacity and a list of available service functions. Each service function has an ID, type, vendor, security level, and CPU consumption.

The main near-source algorithm incrementally builds two service chains:

- `Primary SFC`: the primary service function chain from source to destination.
- `Backup SFC`: a backup service function chain from source to destination.

During construction, the algorithm selects candidate service functions near the current node, evaluates them by security contribution and resource consumption, and updates the primary and backup topologies to reduce overlap. The final chains are evaluated by:

- CPU consumption
- bandwidth consumption
- total resource consumption
- security level
- path length
- security efficiency
- CPU and bandwidth cost
- total cost
- runtime

The baseline algorithm randomly selects service functions and uses a layered graph with shortest-path search to construct service chains, then compares the same metrics.

## Environment

Recommended environment:

- Python 3.10 or newer
- macOS, Linux, or Windows

Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Quick Start

Run the near-source algorithm with the default configuration:

```bash
python chainandnode_near_source_algorithm.py
```

Run the random layered-graph baseline:

```bash
python benchmark_random_layered_algorithm.py
```

Inspect topology degree information:

```bash
python data_config.py
```

Check configured security levels:

```bash
python check_security_level.py
```

## Run Experiments

Compare performance under different topology sizes:

```bash
python Size_topology_compare_algorithms.py
```

Compare performance under different topology degrees:

```bash
python Degree_compare_algorithms.py
```

Compare performance under different service-function counts:

```bash
python SF_count_compare_algorithms.py
```

Compare performance under different security thresholds:

```bash
python SeLR_compare_algorithms.py
```

Run detailed experiment scripts:

```bash
python performance/degree_performance.py
python performance/SF_count_performance.py
python performance/theta_performance.py
```

Most experiment scripts save generated CSV files and figures in the current directory or `combine_result/`. Generated images and Excel files are ignored by Git by default, while representative CSV outputs in `combine_result/` can be kept as example results.

## Configuration

The main experiment data is stored in `data_config.py`, including:

- `G`: default network topology adjacency matrix.
- `degree_2` to `degree_7`: topology variants with different minimum degrees.
- `topology_25`, `topology_30`, `topology_35`: topology variants with different network sizes.
- `nodes_array`: default node resource and SF deployment configuration.
- `sf_array`: service function metadata.
- `vendor_type_security_distribution`: security distribution by vendor and SF type.
- `source`, `dest`: default source and destination nodes, using 0-based indexes.
- `theta`: default security threshold.
- `edge_bandwidth`, `cpu_cost_per_core_per_day`, `bandwidth_cost_per_mbps`: resource and cost parameters.

To run a new scenario, edit these values or pass alternative topology/node/SF arrays into the algorithm functions.

## Example Python Usage

```python
from chainandnode_near_source_algorithm import near_source_algorithm, evaluate_chains
from data_config import G, sf_array, nodes_array, theta, bandwidth_consumption_capacity

pSFP, pSFC, bSFP, bSFC, runtime = near_source_algorithm(
    G,
    sf_array,
    nodes_array,
    theta,
)

primary_metrics, backup_metrics = evaluate_chains(
    pSFP,
    pSFC,
    bSFP,
    bSFC,
    G,
    sf_array,
    nodes_array,
    bandwidth_consumption_capacity,
    runtime,
)
```

## Outputs

Depending on the script, generated outputs may include:

- Algorithm runtime statistics in milliseconds.
- Total cost in dollars per day.
- CPU and bandwidth cost.
- Total security level.
- CSV summaries in `combine_result/`.
- Comparison plots generated by Matplotlib.
- Optional Excel reports generated by `wirte_into_excel.py`.

## Notes for GitHub Publication

This repository is prepared with:

- `.gitignore` to avoid committing virtual environments, caches, local editor files, temporary Code Runner files, generated images, and Excel files.
- `requirements.txt` for dependency installation.
- This `README.md` for project explanation and reproduction steps.

Before making the repository public, consider adding:

- A license file, such as MIT, Apache-2.0, or another license appropriate for your intended reuse policy.
- A short paper/report link if this project is connected to academic work.
- Example figures in a `docs/` directory if you want visual results to appear on the GitHub homepage.

## Citation / Resume Description

Suggested short description for a resume or personal homepage:

> Implemented and evaluated security-aware service function chain placement algorithms for NFV networks, including near-source primary/backup chain construction, random layered-graph benchmarking, and sensitivity experiments across topology size, node degree, SF count, and security thresholds.
