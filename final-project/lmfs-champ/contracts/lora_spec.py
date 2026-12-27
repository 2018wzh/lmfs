"""LoRA targets bound to the Qwen3.5-4B-Base checkpoint."""
LANGUAGE_LORA_PATTERN = r"^model\.language_model\.layers\.\d+\.(?:mlp\.(?:gate_proj|up_proj|down_proj)|self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj))$"
EXPECTED_LANGUAGE_LORA_MODULES = 200
LANGUAGE_LORA_R = 128
LANGUAGE_LORA_ALPHA = 256
LANGUAGE_LORA_DROPOUT = 0.05
VIT_LORA_PATTERN = r"^model\.visual\.blocks\.(?:20|21|22|23)\.(?:attn\.(?:qkv|proj)|mlp\.(?:linear_fc1|linear_fc2))$"
PROJECTOR_LORA_PATTERN = r"^model\.visual\.merger\.linear_fc[12]$"
EXPECTED_VISION_LORA_MODULES = 18
EXPECTED_EXP_B_LORA_MODULES = 218
VIT_LORA_R = 16
VIT_LORA_ALPHA = 32
PROJECTOR_LORA_R = 32
PROJECTOR_LORA_ALPHA = 64
