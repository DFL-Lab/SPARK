# SPARK Baselines

This directory contains decentralized baseline runners used to compare against
SPARK under the same data, topology, and logging conventions.

## Baseline Methods

- `dfedavg/`: grid search wrapper for decentralized FedAvg-style runs.
- `dfedavgm/`: DFedAvgM runner and quantized DFedAvgM runner.
- `dfedsam/`: DFedSAM runner and quantized DFedSAM runner.
- `dpsgd/`: grid search wrapper for D-PSGD-style runs.

Default baseline configuration files live in:

```text
baseline_configs/
```

The default configs use repository-relative paths, for example:

```text
data/fmnist/train.dat
data/fmnist/test.dat
data/user_with_data/fmnist300/a0.1/user_dataidx_map_0.10_0.dat
```

Run commands from the repository root, for example:

```bash
python baselines/dfedavgm/dfedavgm.py baseline_configs/config_dfedavgm.yaml
python baselines/dfedsam/dfedsam.py baseline_configs/config_dfedsam.yaml
python baselines/dfedavgm/dfedavgm_quantize.py baseline_configs/config_dfedavgm_quantize.yaml
```
