# SPARK: Stable Momentum-Accelerated Neural Tangent Kernels for Heterogeneous Decentralized Federated Learning

This repository contains the implementation of **SPARK**, a momentum-accelerated
neural tangent kernel method for heterogeneous decentralized federated learning.

## Introduction

SPARK combines momentum acceleration with stage-wise annealed soft-target
regularization over neighborhood-aggregated data to stabilize accelerated neural
tangent kernel updates under statistical heterogeneity. Random projection is
available as an optional Jacobian-compression extension.

![Overview of SPARK (revised manuscript)](overview.png)

**Abstract.** Decentralized federated learning (DFL) enables collaborative model
training without a central server, but faces challenges under statistical
heterogeneity. Recent work has shown that neural tangent kernel (NTK) methods
achieve faster convergence than gradient-based updates in DFL, while momentum
has proven effective for accelerating gradient-based federated learning.
However, directly applying momentum to NTK updates can lead to unstable training
under heterogeneous data. We propose SPARK, which combines momentum acceleration
with stage-wise annealed soft-target regularization over neighborhood-aggregated
data to mitigate perturbations in accelerated NTK updates. We derive a
non-convex convergence bound under an inexact-descent condition and
theoretically characterize the annealed soft-target mechanism. Under high
heterogeneity, SPARK reaches 85% test accuracy in about 3× fewer communication
rounds than NTK-based baselines while attaining higher final accuracy across
heterogeneity levels. We validate SPARK across multiple datasets, network
topologies, and heterogeneity settings. Source code is available at
[anonymous.4open.science/r/spark-repro/README.md](https://anonymous.4open.science/r/spark-repro/README.md).

## Prerequisites

1. Create and activate a Conda environment with Python 3.10:

   ```bash
   conda create -n spark python=3.10
   conda activate spark
   ```

2. Install PyTorch for your CUDA version by following the
   [official PyTorch instructions](https://pytorch.org/get-started/locally/).

3. Install the remaining dependencies:

   ```bash
   conda env update -n spark -f environment.yml
   ```

CUDA is recommended because empirical NTK computation is memory- and
compute-intensive.

## Reproducing SPARK

Run all commands from the repository root.

The experiment configuration is located at:

```text
utils/spark_configs/config_spark_fmnist_noiid01.yaml
```

Run SPARK with:

```bash
python main.py spark_configs/config_spark_fmnist_noiid01.yaml
```

The configuration path passed to `main.py` is resolved from the `utils/`
directory. Dataset paths are resolved from the repository root.

The provided configuration runs SPARK on heterogeneous Fashion-MNIST using 300
clients, 30 communication rounds, and a degree-5 regular communication graph.

## Configuration

The main options in `config_spark_fmnist_noiid01.yaml` include:

| Option | Description |
| --- | --- |
| `device` | Compute device, such as `cuda` or `cpu` |
| `rounds` | Number of communication rounds |
| `users` | Number of decentralized clients |
| `topology` | Communication graph type |
| `d` | Degree of the regular communication graph |
| `lr` | NTK evolution learning rate |
| `lr_decay` | Learning-rate decay |
| `local_batch_size` | Number of local samples assigned to each client |
| `jac_batch_size` | Chunk size used for Jacobian computation |
| `use_projection` | Enable or disable random projection |
| `projection_dim` | Projection dimension |
| `use_distillation` | Enable stage-wise soft-label regularization |
| `warmup_rounds` | Number of hard-label warm-up rounds |
| `global_momentum` | Momentum coefficient |
| `use_nesterov` | Enable Nesterov acceleration |
| `train_data_dir` | Training dataset path |
| `test_data_dir` | Test dataset path |
| `user_with_data` | Client data-partition path |
| `record_dir` | Serialized result output path |
| `log_file` | Training log output path |

## Outputs

During training, the program reports:

- average client loss;
- average client test accuracy;
- aggregated-model test accuracy;
- selected NTK evolution timestep;
- elapsed training time.

The serialized records and training logs are written to the locations specified
by `record_dir` and `log_file` in the configuration file.

## File Structure

```text
spark-master/
|-- main.py                    # Main SPARK entry point
|-- environment.yml           # Conda dependencies
|-- overview.png              # SPARK framework overview
|-- fedlearning/               # Models, NTK evolution, topology, and optimizer
|-- utils/
|   |-- spark_configs/         # SPARK configuration
|   |-- ntk_dfl_configs/       # NTK-DFL configurations
|   `-- baseline_configs/      # Baseline configurations
|-- data/                      # Datasets and client partitions
|-- baselines/                 # Baseline implementations
|-- scripts/                   # Experiment scripts
`-- records/                   # Training logs and serialized results
```

## Notes

- Keep `record_path` as `null` when starting a new run.
- To resume training, set `record_path` to an existing serialized record.
- If GPU memory is insufficient, reduce `jac_batch_size`.
