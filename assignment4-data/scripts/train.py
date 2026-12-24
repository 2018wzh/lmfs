from __future__ import annotations

import argparse
import json
import os
import time

from contextlib import nullcontext
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

# ============================================================
# NCCL settings for RTX 5090
# ============================================================

os.environ["NCCL_SHM_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["NCCL_ALGO"] = "Ring"

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import trange

from cs336_basics.data import get_batch
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import get_cosine_lr
from cs336_basics.train_config import Config, PathsConfig


# ============================================================
# 1. Experiment tracking
# ============================================================

def init_tracker(cfg, world_size):

    config_dict = asdict(cfg)

    config_dict["paths"] = {
        k: str(v)
        for k, v in config_dict["paths"].items()
    }

    config_dict["world_size"] = world_size

    config_dict["global_batch_size"] = (
        cfg.training.train_batch_size
        * world_size
        * cfg.training.gradient_accumulation_steps
    )

    config_dict["total_training_tokens"] = (
        config_dict["global_batch_size"]
        * cfg.model.context_length
        * cfg.training.train_steps
    )

    config_dict["gpu_name"] = torch.cuda.get_device_name(0)

    config_dict["cuda_visible_devices"] = os.environ.get(
        "CUDA_VISIBLE_DEVICES"
    )

    if cfg.training.logger_backend == "wandb":

        import wandb as tracker

        tracker.init(
            project=cfg.training.wandb_project,
            entity=cfg.training.wandb_entity,
            name=cfg.training.experiment_name,
            config=config_dict,
        )

    elif cfg.training.logger_backend == "swanlab":

        import swanlab as tracker

        Path(cfg.training.swanlab_logdir).mkdir(
            parents=True,
            exist_ok=True,
        )

        tracker.init(
            project=cfg.training.swanlab_project,
            workspace=cfg.training.swanlab_workspace,
            experiment_name=cfg.training.experiment_name,
            mode=cfg.training.swanlab_mode,
            logdir=cfg.training.swanlab_logdir,
            config=config_dict,
        )

    else:
        raise ValueError(
            f"Unknown logger: {cfg.training.logger_backend}"
        )

    return tracker


# ============================================================
# 2. Validation
# ============================================================

@torch.no_grad()
def estimate_dev_loss(
    model,
    dev_dataset,
    cfg,
    device,
):

    model.eval()

    losses = torch.zeros(
        cfg.training.eval_iterations,
        device=device,
    )

    # Use identical validation samples across groups.
    with torch.random.fork_rng(devices=[]):

        torch.random.default_generator.manual_seed(
            cfg.training.seed + 10000
        )

        for i in range(cfg.training.eval_iterations):

            x, y = get_batch(
                dev_dataset,
                batch_size=cfg.training.eval_batch_size,
                context_length=cfg.model.context_length,
                device=device,
            )

            logits = model(x)

            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
            )

            losses[i] = loss.detach()

    model.train()

    return losses.mean().item()


# ============================================================
# 3. Save latest checkpoint
# ============================================================

def save_checkpoint(
    model,
    optimizer,
    cfg,
    step,
    dev_loss,
):

    checkpoint_path = cfg.paths.model_output / "latest.pt"
    temp_path = cfg.paths.model_output / "latest.tmp"

    config_dict = asdict(cfg)

    config_dict["paths"] = {
        k: str(v)
        for k, v in config_dict["paths"].items()
    }

    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config_dict,
            "eval_loss": dev_loss,
        },
        temp_path,
    )

    os.replace(temp_path, checkpoint_path)

    print(f"Checkpoint saved: {checkpoint_path}")


# ============================================================
# 4. Training
# ============================================================

def train_from_config(cfg: Config):

    # --------------------------------------------------------
    # Check GPU allocation
    # --------------------------------------------------------

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError(
            "Please set CUDA_VISIBLE_DEVICES "
            "to your assigned GPU IDs."
        )

    if torch.cuda.device_count() != 2:
        raise RuntimeError(
            "Exactly 2 GPUs must be visible. "
            "Please check CUDA_VISIBLE_DEVICES."
        )

    # --------------------------------------------------------
    # Initialize DDP
    # --------------------------------------------------------

    local_rank = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local_rank)

    dist.init_process_group(
        backend="nccl",
        timeout=timedelta(minutes=60),
    )

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    device = f"cuda:{local_rank}"
    is_master_process = rank == 0

    if world_size != 2:
        raise ValueError(
            "This assignment requires 2 GPUs."
        )

    torch.set_float32_matmul_precision("high")

    torch.manual_seed(cfg.training.seed)

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    train_data = np.memmap(
        cfg.paths.train_bin,
        dtype=np.uint16,
        mode="r",
    )

    dev_data = np.memmap(
        cfg.paths.valid_bin,
        dtype=np.uint16,
        mode="r",
    )

    if len(train_data) <= cfg.model.context_length:
        raise ValueError("Training dataset is too small.")

    if len(dev_data) <= cfg.model.context_length:
        raise ValueError("Validation dataset is too small.")

    # --------------------------------------------------------
    # Initialize model
    # --------------------------------------------------------

    model = BasicsTransformerLM(
        vocab_size=cfg.model.vocab_size,
        context_length=cfg.model.context_length,
        d_model=cfg.model.d_model,
        num_layers=cfg.model.num_layers,
        num_heads=cfg.model.num_heads,
        d_ff=cfg.model.d_ff,
        rope_theta=cfg.model.rope_theta,
    )

    model = model.to(device)

    raw_model = model

    if cfg.training.compile:
        model = torch.compile(model)

    model = DDP(
        model,
        device_ids=[local_rank],
    )

    # Different sampling seeds for each GPU.
    torch.manual_seed(cfg.training.seed + rank)

    # --------------------------------------------------------
    # Training information
    # --------------------------------------------------------

    accumulation_steps = (
        cfg.training.gradient_accumulation_steps
    )

    global_batch_size = (
        cfg.training.train_batch_size
        * world_size
        * accumulation_steps
    )

    tokens_per_step = (
        global_batch_size
        * cfg.model.context_length
    )

    total_training_tokens = (
        tokens_per_step
        * cfg.training.train_steps
    )

    tracker = None

    if is_master_process:

        cfg.paths.model_output.mkdir(
            parents=True,
            exist_ok=True,
        )

        tracker = init_tracker(cfg, world_size)

        total_params = sum(
            p.numel() for p in raw_model.parameters()
        )

        print("=" * 60)
        print("Assignment 4: Data")
        print("=" * 60)

        print(
            "CUDA_VISIBLE_DEVICES:",
            os.environ["CUDA_VISIBLE_DEVICES"],
        )

        print(f"GPU count: {world_size}")
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
        print(f"Model parameters: {total_params:,}")
        print(f"Global batch size: {global_batch_size}")
        print(f"Tokens per step: {tokens_per_step:,}")
        print(f"Training steps: {cfg.training.train_steps:,}")
        print(f"Total training tokens: {total_training_tokens:,}")
        print(f"Dataset tokens: {len(train_data):,}")
        print(f"Validation tokens: {len(dev_data):,}")
        print(f"Logger: {cfg.training.logger_backend}")

        print("=" * 60)

        with open(
            cfg.paths.model_output / "model_config.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(asdict(cfg.model), f, indent=4)

        with open(
            cfg.paths.model_output / "training_config.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(asdict(cfg.training), f, indent=4)

    # --------------------------------------------------------
    # Initialize AdamW optimizer
    # --------------------------------------------------------

    decay_params = [
        p for p in model.parameters()
        if p.requires_grad and p.dim() >= 2
    ]

    no_decay_params = [
        p for p in model.parameters()
        if p.requires_grad and p.dim() < 2
    ]

    optimizer = torch.optim.AdamW(
        [
            {
                "params": decay_params,
                "weight_decay": cfg.training.weight_decay,
            },
            {
                "params": no_decay_params,
                "weight_decay": 0.0,
            },
        ],
        lr=cfg.training.lr,
        betas=(
            cfg.training.adam_beta1,
            cfg.training.adam_beta2,
        ),
        eps=cfg.training.adam_eps,
        fused=True,
    )

    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[cfg.training.dtype]

    optimizer.zero_grad(set_to_none=True)

    model.train()

    progress_bar = trange(
        cfg.training.train_steps,
        desc="Training",
        disable=not is_master_process,
    )

    # --------------------------------------------------------
    # Initialize timing
    # --------------------------------------------------------

    dist.barrier()
    torch.cuda.synchronize()

    training_start_time = time.perf_counter()
    last_log_time = training_start_time

    validation_losses = []

    # ========================================================
    # Training loop
    # ========================================================

    for i in progress_bar:

        step = i + 1

        # Learning rate schedule
        lr = get_cosine_lr(
            i,
            max_learning_rate=cfg.training.lr,
            min_learning_rate=cfg.training.lr * 0.1,
            warmup_iters=int(
                cfg.training.train_steps
                * cfg.training.warmup_ratio
            ),
            cosine_cycle_iters=cfg.training.train_steps,
        )

        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        step_loss = torch.zeros(
            (),
            device=device,
        )

        # ----------------------------------------------------
        # Gradient accumulation
        # ----------------------------------------------------

        for micro_step in range(accumulation_steps):

            x, y = get_batch(
                train_data,
                batch_size=cfg.training.train_batch_size,
                context_length=cfg.model.context_length,
                device=device,
            )

            sync_context = (
                model.no_sync()
                if micro_step < accumulation_steps - 1
                else nullcontext()
            )

            with sync_context:

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch_dtype,
                    enabled=torch_dtype != torch.float32,
                ):

                    logits = model(x)

                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        y.reshape(-1),
                    )

                    loss = loss / accumulation_steps

                loss.backward()

                step_loss += loss.detach()

        # ----------------------------------------------------
        # Gradient clipping
        # ----------------------------------------------------

        if cfg.training.max_grad_norm is not None:

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                cfg.training.max_grad_norm,
            )

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        metrics = {}

        # ----------------------------------------------------
        # Training logs
        # ----------------------------------------------------

        if step % cfg.training.log_interval == 0:

            dist.all_reduce(
                step_loss,
                op=dist.ReduceOp.SUM,
            )

            step_loss /= world_size

            if is_master_process:

                torch.cuda.synchronize()

                current_time = time.perf_counter()

                elapsed_time = (
                    current_time - training_start_time
                )

                interval_time = (
                    current_time - last_log_time
                )

                tokens_per_second = (
                    tokens_per_step
                    * cfg.training.log_interval
                    / interval_time
                )

                peak_memory_gb = (
                    torch.cuda.max_memory_allocated(device)
                    / 1024**3
                )

                train_loss = step_loss.item()

                progress_bar.set_postfix(
                    loss=f"{train_loss:.4f}",
                    lr=f"{lr:.2e}",
                    tokens_s=f"{tokens_per_second:.0f}",
                    hours=f"{elapsed_time / 3600:.2f}",
                    memory=f"{peak_memory_gb:.2f}GB",
                )

                metrics["train_loss"] = train_loss
                metrics["lr"] = lr

                metrics["tokens_per_second"] = (
                    tokens_per_second
                )

                metrics["elapsed_hours"] = (
                    elapsed_time / 3600
                )

                metrics["peak_memory_gb"] = (
                    peak_memory_gb
                )

                metrics["trained_tokens"] = (
                    step * tokens_per_step
                )

                last_log_time = current_time

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        if (
            step % cfg.training.eval_interval == 0
            or step == cfg.training.train_steps
        ):

            dist.barrier()

            if is_master_process:

                validation_start_time = time.perf_counter()

                dev_loss = estimate_dev_loss(
                    model=raw_model,
                    dev_dataset=dev_data,
                    cfg=cfg,
                    device=device,
                )

                validation_time = (
                    time.perf_counter()
                    - validation_start_time
                )

                validation_losses.append(dev_loss)

                metrics["eval_loss"] = dev_loss
                metrics["eval_time_seconds"] = validation_time

                print(
                    f"\nStep {step}, "
                    f"Validation Loss: {dev_loss:.6f}, "
                    f"Validation Time: {validation_time:.2f}s"
                )

                # Calculate mean of the latest 8 validations.
                if len(validation_losses) >= 8:

                    mean_last_8 = (
                        sum(validation_losses[-8:]) / 8
                    )

                    metrics["last_8_eval_loss"] = mean_last_8

                    print(
                        f"Last 8 mean validation loss: "
                        f"{mean_last_8:.6f}"
                    )

                # Save validation results locally.
                with open(
                    cfg.paths.model_output
                    / "validation_results.json",
                    "w",
                    encoding="utf-8",
                ) as f:

                    json.dump(
                        {
                            "step": step,
                            "validation_losses": validation_losses,
                            "last_8_mean": (
                                sum(validation_losses[-8:]) / 8
                                if len(validation_losses) >= 8
                                else None
                            ),
                        },
                        f,
                        indent=4,
                    )

                # Save the latest checkpoint.
                if cfg.training.save_checkpoints:

                    save_checkpoint(
                        model=raw_model,
                        optimizer=optimizer,
                        cfg=cfg,
                        step=step,
                        dev_loss=dev_loss,
                    )

            dist.barrier()

        # ----------------------------------------------------
        # Record metrics
        # ----------------------------------------------------

        if is_master_process and metrics:

            tracker.log(
                metrics,
                step=step,
            )

    # ========================================================
    # Save final model
    # ========================================================

    if is_master_process:

        torch.save(
            raw_model.state_dict(),
            cfg.paths.model_output / "model.pt",
        )

        total_time = (
            time.perf_counter() - training_start_time
        )

        print("=" * 60)
        print("Training completed.")
        print(f"Total training time: {total_time / 3600:.2f} h")

        print(
            f"Average throughput: "
            f"{total_training_tokens / total_time:.2f} tokens/s"
        )

        if len(validation_losses) >= 8:

            final_score = sum(validation_losses[-8:]) / 8

            print(f"Final evaluation score: {final_score:.6f}")

        print(f"Model saved to: {cfg.paths.model_output}")
        print("=" * 60)

        tracker.finish()

    dist.barrier()


# ============================================================
# 5. Local training entrypoint
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train-bin",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--valid-bin",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--model-output",
        type=Path,
        default=Path("./outputs"),
    )

    parser.add_argument(
        "--experiment-name",
        type=str,
        default="group_01",
    )

    parser.add_argument(
        "--logger-backend",
        type=str,
        choices=["wandb", "swanlab"],
        default="swanlab",
    )

    args = parser.parse_args()

    cfg = Config(
        paths=PathsConfig(
            train_bin=args.train_bin,
            valid_bin=args.valid_bin,
            model_output=args.model_output,
        )
    )

    cfg.training.experiment_name = args.experiment_name
    cfg.training.logger_backend = args.logger_backend

    try:

        train_from_config(cfg)

    finally:

        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
