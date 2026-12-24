from dataclasses import dataclass, field
from pathlib import Path




@dataclass
class PathsConfig:
    train_bin: Path
    valid_bin: Path
    model_output: Path




@dataclass
class ModelConfig:
    vocab_size: int = 50257
    context_length: int = 512


    d_model: int = 768
    d_ff: int = 2048
    num_layers: int = 12
    num_heads: int = 12


    rope_theta: float = 10000.0




@dataclass
class TrainingConfig:
    seed: int = 0
    dtype: str = "bfloat16"


    # 2 x RTX 5090 (32GB per GPU)
    # Global batch size = 16 * 2 * 4 = 128
    train_batch_size: int = 16
    eval_batch_size: int = 16
    train_steps: int = 50_000
    gradient_accumulation_steps: int = 4


    # Training
    compile: bool = True
    device: str = "cuda"
    max_grad_norm: float | None = 1.0


    # Evaluation
    eval_iterations: int = 200
    eval_interval: int = 2_000


    # Learning rate
    lr: float = 1e-3
    warmup_ratio: float = 0.01


    # AdamW
    weight_decay: float = 0.1
    adam_beta1: float = 0.9
    adam_beta2: float = 0.98
    adam_eps: float = 1e-9


    # Experiment tracking
    logger_backend: str = "swanlab"
    experiment_name: str = "group_01"


    # Weights & Biases
    wandb_project: str | None = "assignment4-data"
    wandb_entity: str | None = None


    # SwanLab
    swanlab_project: str = "assignment4-data"
    swanlab_workspace: str | None = None
    swanlab_mode: str = "online"
    swanlab_logdir: str = "../swanlog"


    # Logging
    log_interval: int = 20


    # Checkpoints
    save_checkpoints: bool = True




@dataclass
class Config:
    paths: PathsConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(
        default_factory=TrainingConfig
    )
