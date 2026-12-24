# CS336 Spring 2026 Assignment 4: Data

## LMFS 2026

正式方案为小写 **w**。50,000 步结束后，最后 8 次验证 Loss 均值为 **3.430716306**。
查看 [w 配方与复现步骤](w/README.md)、[核验记录](w/result.json) 和 [SwanLab 实验](https://swanlab.cn/@2018wzh/assignment4-data/runs/uk1y9xul/chart)。

本目录基于 [Stanford CS336 Assignment 4 的 0555bea](https://github.com/stanford-cs336/assignment4-data/tree/0555bea66369872d912652debf10b115ca0688c8)。
按 [LMFS 作业四说明](https://dasellmg.yuque.com/org-wiki-dasellmg-vsl5wg/lmfs2026/cobklt1yp0vudg1p)（2026-12-23 训练版本），
已用课程原文替换 [训练配置](cs336_basics/train_config.py) 和 [训练入口](scripts/train.py)。
下方保留 Stanford 原说明。校内实验使用课程提供的 WET 文件和验证集，无需运行下方的 Modal 下载流程。

- 课程数据位于 `/home/commoncrawl/cc202647-2000/` 和 `/ai/lmfs2026/commoncrawl/cc202647-2000/`，选择一处读取。
  清洗语料、标注样本、模型和日志放在仓库外或本目录的 `data/` 下。
- 训练集逐篇使用 GPT-2 编码，以 `<|endoftext|>`（50256）分隔，连续写入无文件头的 `uint16` 文件。
  验证集使用课程发布的 Paloma `c4_100_domains`，位于 `/data/lmfs2026/paloma/paloma_c4_100_domain.bin`。
- 在本目录执行 `uv run torchrun --standalone --nproc_per_node=2 scripts/train.py` 时，需传入
  `--train-bin`、`--valid-bin`、`--model-output`、`--experiment-name` 和 `--logger-backend wandb`。
  选择 SwanLab 时改用 `uv run --with swanlab torchrun` 和 `--logger-backend swanlab`，其余参数相同。
  保持课程模型与训练超参数不变，保留完整训练日志，以最后 8 次 `eval_loss` 的算术平均值计分。

## Stanford handout

For a full description of the assignment, see the assignment handout at
[cs336_assignment4_data.pdf](./cs336_assignment4_data.pdf)

If you see any issues with the assignment handout or code, please feel free to
raise a GitHub issue or open a pull request with a fix.

## Setup

This directory is organized as follows:

- [`./cs336_basics`](./cs336_basics): This module contains the staff 
  implementation of the language model from assignment 1. You will use this training code
  to train an LM on your filtered data. You should not modify the training logic, since
  your leaderboard submission must use it exactly.
- [`./cs336_data`](./cs336_data): This folder is basically empty! This is the
  module where you will implement code to filter and process the data.

Visually, it should look something like:

``` sh
.
├── cs336_basics  # A python module named cs336_basics
│   └── ... an optimized training implementation ...
├── cs336_data  # TODO(you): code that you'll write for assignment 4
│   ├── __init__.py
│   └── ... TODO(you): any other files or folders you need for assignment 4 ...
├── README.md
├── pyproject.toml
└── ... TODO(you): other files or folders you need for assignment 4 ...
```

As in previous assignments, we use `uv` to manage dependencies.

## Downloading data

### For students

Data is available at `/shared-data`, such as `uv run modal shell ./scripts/download_data.py::main --cmd "ls -l /shared-data"`

To only download the files needed for running offline, run `uv run scripts/download_data.py --offline-only`.
To download all data for the students, run `uv run modal run scripts/download_data.py`

### For non-students

To only download the files needed for running offline, run `uv run scripts/download_data.py --offline-only`.

Implement the method `is_english` in [`./cs336_data/wet_files.py`](./cs336_data/wet_files.py) before downloading the full non-offline data.

#### Modal

Remove `environment_name` from `shared_data_volume` in [`./cs336_data/modal_utils.py`](./cs336_data/modal_utils.py)

```python
uv run modal run scripts/download_data.py
```

#### Non-modal

Change the path in [`./cs336_data/common.py`](./cs336_data/common.py) and run `uv run scripts/download_data.py`.

Consider changing `n_files` for `EnglishWetFiles` in [`./cs336_data/wet_files.py`](./cs336_data/wet_files.py) if you want to download less than 2.5k WET files.

## Training on Modal

The Modal entrypoint in [`./scripts/train.py`](./scripts/train.py) contains the full training config; pass the path to your GPT-2-tokenized training data with `--train-bin`.

The final training run uses 8 B200 GPUs:

```sh
uv run modal run scripts/train.py --train-bin /root/data/your_data.bin
```

## Submitting

To submit, run `./test_and_make_submission.sh` . This script will install your
code's dependencies, run tests, and create a zip with the output. We
should be able to unzip your submitted tarball and run
`./test_and_make_submission.sh` to verify your test results.
