# LMFS Benchmark 52（16卡本地题库）

本目录包含52套固定题库，目录名为连续两位序号 `01`–`52`。每套16道题，顺序固定为 ARC、图谜、诗经、脑筋急转弯、数学、Python、角色识别、猜物，每类各2道。

## 启动

在本目录运行：

```bash
python run_bank16.py 01
```

启动器会复用上一级项目已有的 `practice/` 和 `static/`，并在临时目录中适配16卡题库，不修改课程裁判源文件。题库序号本身不带开发、回归、高难或留出限制，实验时由使用者自行安排。

## 离线评测

```bash
cd eval16
python -m lmfs_eval --banks 01 14 --kinds arc picture poem riddle math code cast --hints paired
```

默认只做预检，不调用模型。猜物题使用 `python -m lmfs_eval.duel --judge human --banks 01 --slot 15`。

## 文件说明

- `banks/` 保存52套 `cards.json`
- `manifest.csv` 保存每套题卡文件哈希
- `run_bank16.py` 是16卡启动器
- `eval16/` 是离线单题评测和猜物对战入口

## 来源

ARC题改编自公开 ARC training 数据，Python题改编自 MBPP test 分区。来源和许可证文件保留在本目录。诗经来源声明见 `poetry.txt`，Twemoji图标声明见 `twemoji.txt`。
