"""FL PixelGen Training Config node — bundles all training hyperparameters."""

from types import SimpleNamespace


class FL_PixelGen_TrainingConfig:
    """Configure LoRA training hyperparameters for PixelGen REPA training."""

    RETURN_TYPES = ("PIXELGEN_TRAINING_CONFIG",)
    RETURN_NAMES = ("config",)
    FUNCTION = "build_config"
    CATEGORY = "FL/PixelGen/Training"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # LoRA
                "lora_rank": ("INT", {
                    "default": 8, "min": 1, "max": 128,
                    "tooltip": "Number of low-rank dimensions per adapter. Higher rank = more expressive but slower training and larger files. Start with 8, increase to 16-32 for complex styles.",
                }),
                "lora_alpha": ("INT", {
                    "default": 16, "min": 1, "max": 256,
                    "tooltip": "Scaling factor for LoRA weights. Typically set to 2x the rank. Higher values make the LoRA effect stronger during training.",
                }),
                "lora_dropout": ("FLOAT", {
                    "default": 0.1, "min": 0.0, "max": 0.5, "step": 0.01,
                    "tooltip": "Randomly drops LoRA connections during training to prevent overfitting. 0.1 is a good default; increase to 0.2-0.3 for very small datasets.",
                }),
                # Training
                "learning_rate": ("FLOAT", {
                    "default": 1e-4, "min": 1e-6, "max": 1e-2, "step": 1e-6,
                    "tooltip": "How fast the model learns. Too high causes instability, too low learns nothing. 1e-4 is a solid starting point; lower to 5e-5 if loss is noisy.",
                }),
                "epochs": ("INT", {
                    "default": 100, "min": 1, "max": 10000,
                    "tooltip": "Number of full passes through the dataset. More epochs = more training. Watch the loss curve — if it plateaus or rises, you're overfitting.",
                }),
                "batch_size": ("INT", {
                    "default": 1, "min": 1, "max": 8,
                    "tooltip": "Images processed in parallel per step. Higher values give smoother gradients but use more VRAM. Effective batch = batch_size x gradient_accumulation.",
                }),
                "gradient_accumulation": ("INT", {
                    "default": 4, "min": 1, "max": 32,
                    "tooltip": "Simulates a larger batch by accumulating gradients across multiple steps before updating weights. Increase this instead of batch_size to save VRAM.",
                }),
                "save_every": ("INT", {
                    "default": 10, "min": 1, "max": 1000,
                    "tooltip": "Save a checkpoint every N epochs. Lower values give more recovery points but use more disk space. Also triggers validation inference if a prompt is set.",
                }),
                "max_grad_norm": ("FLOAT", {
                    "default": 1.0, "min": 0.1, "max": 10.0, "step": 0.1,
                    "tooltip": "Clips large gradients to prevent training explosions. 1.0 is standard. Only increase if training is very stable and loss is stalling.",
                }),
                "seed": ("INT", {
                    "default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                    "tooltip": "Random seed for reproducibility. Same seed + same settings = same training run.",
                }),
            },
            "optional": {
                "warmup_steps": ("INT", {
                    "default": 100, "min": 0, "max": 10000,
                    "tooltip": "Gradually ramps up the learning rate from 10% to full over this many steps. Prevents early instability. 100 steps is a safe default.",
                }),
                # REPA loss weights
                "feat_loss_weight": ("FLOAT", {
                    "default": 0.5, "min": 0.0, "max": 10.0, "step": 0.1,
                    "tooltip": "Weight for cosine feature alignment between denoiser and DINOv2 features (REPA). Higher values push the model to match DINOv2's semantic understanding.",
                }),
                "lpips_weight": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1,
                    "tooltip": "Weight for LPIPS perceptual loss. Encourages outputs that look perceptually similar to the target. Higher values prioritize visual quality over exact pixel matching.",
                }),
                "dino_weight": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1,
                    "tooltip": "Weight for DINO multi-layer feature matching loss. Guides the model to capture high-level structure and object features from DINOv2.",
                }),
                "percept_ratio": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1,
                    "tooltip": "Global multiplier for all perceptual losses (LPIPS + DINO). Scale this to balance perceptual quality vs flow matching fidelity.",
                }),
                "noise_gating_threshold": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Only apply perceptual losses when timestep t >= this threshold. Focuses perceptual guidance on less noisy samples where image structure is visible. 0 = always apply.",
                }),
                "cfg_dropout": ("FLOAT", {
                    "default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Probability of dropping text conditioning during training. Teaches the model to generate without text guidance, improving classifier-free guidance quality at inference.",
                }),
                "output_dir": ("STRING", {
                    "default": "./output/pixelgen", "multiline": False,
                    "tooltip": "Directory where training checkpoints and validation images are saved.",
                }),
            },
        }

    def build_config(self, lora_rank, lora_alpha, lora_dropout,
                     learning_rate, epochs, batch_size, gradient_accumulation,
                     save_every, max_grad_norm, seed,
                     warmup_steps=100, feat_loss_weight=0.5, lpips_weight=1.0,
                     dino_weight=1.0, percept_ratio=1.0, noise_gating_threshold=0.0,
                     cfg_dropout=0.1, output_dir="./output/pixelgen"):
        config = {
            "lora": SimpleNamespace(
                r=lora_rank,
                alpha=lora_alpha,
                dropout=lora_dropout,
                target_modules=["qkv_x", "kv_y", "proj", "w12", "w3", "qkv"],
                bias="none",
            ),
            "training": SimpleNamespace(
                learning_rate=learning_rate,
                max_epochs=epochs,
                batch_size=batch_size,
                gradient_accumulation_steps=gradient_accumulation,
                save_every_n_epochs=save_every,
                max_grad_norm=max_grad_norm,
                seed=seed,
                warmup_steps=warmup_steps,
                weight_decay=0.01,
                output_dir=output_dir,
            ),
            "repa": SimpleNamespace(
                feat_loss_weight=feat_loss_weight,
                lpips_weight=lpips_weight,
                dino_weight=dino_weight,
                percept_ratio=percept_ratio,
                noise_gating_threshold=noise_gating_threshold,
                cfg_dropout=cfg_dropout,
                align_layer=8,
                dino_layers=[11],
                timeshift=1.0,
            ),
        }
        return (config,)
