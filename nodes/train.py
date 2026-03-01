"""FL PixelGen Train node — REPA training with LoRA for pixel-space diffusion."""

import copy
import json
import logging
import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingWarmRestarts, SequentialLR
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms

try:
    from comfy.utils import ProgressBar
except ImportError:
    ProgressBar = None

try:
    from server import PromptServer
    WEBSOCKET_AVAILABLE = True
except ImportError:
    WEBSOCKET_AVAILABLE = False

logger = logging.getLogger("FL_PixelGen")

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}


# ---------------------------------------------------------------------------
# WebSocket helpers
# ---------------------------------------------------------------------------

def send_training_update(node_id, data):
    if WEBSOCKET_AVAILABLE and PromptServer.instance is not None:
        PromptServer.instance.send_sync(
            "pixelgen.training.progress",
            {"node": str(node_id), **data},
        )


# ---------------------------------------------------------------------------
# Inference-taint removal (adapted from AceStep Training)
# ---------------------------------------------------------------------------

def replace_inference_modules(module, device=None, dtype=None, prefix=""):
    """Replace all modules whose weights were created inside inference_mode
    with fresh PyTorch modules so they can participate in gradient computation."""
    from src.models.layers.rmsnorm import _RMSNorm

    replaced = {"Linear": 0, "LayerNorm": 0, "RMSNorm": 0, "Embedding": 0}

    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        replaced_child = None

        if isinstance(child, nn.Linear):
            replaced_child = nn.Linear(
                child.in_features, child.out_features,
                bias=child.bias is not None,
                device=child.weight.device, dtype=child.weight.dtype,
            )
            with torch.no_grad():
                replaced_child.weight.copy_(child.weight.data)
                if child.bias is not None:
                    replaced_child.bias.copy_(child.bias.data)
            replaced["Linear"] += 1

        elif isinstance(child, nn.LayerNorm):
            replaced_child = nn.LayerNorm(
                child.normalized_shape, eps=child.eps,
                elementwise_affine=child.weight is not None,
                device=child.weight.device if child.weight is not None else device,
                dtype=child.weight.dtype if child.weight is not None else dtype,
            )
            if child.weight is not None:
                with torch.no_grad():
                    replaced_child.weight.copy_(child.weight.data)
            if child.bias is not None:
                with torch.no_grad():
                    replaced_child.bias.copy_(child.bias.data)
            replaced["LayerNorm"] += 1

        elif isinstance(child, _RMSNorm):
            new_norm = _RMSNorm(
                child.weight.shape[0], eps=child.variance_epsilon,
            )
            with torch.no_grad():
                new_norm.weight.copy_(child.weight.data)
            new_norm = new_norm.to(device=child.weight.device, dtype=child.weight.dtype)
            replaced_child = new_norm
            replaced["RMSNorm"] += 1

        elif isinstance(child, nn.Embedding):
            replaced_child = nn.Embedding(
                child.num_embeddings, child.embedding_dim,
                padding_idx=child.padding_idx,
                device=child.weight.device, dtype=child.weight.dtype,
            )
            with torch.no_grad():
                replaced_child.weight.copy_(child.weight.data)
            replaced["Embedding"] += 1

        if replaced_child is not None:
            setattr(module, name, replaced_child)
        else:
            child_replaced = replace_inference_modules(child, device, dtype, full_name)
            for k, v in child_replaced.items():
                replaced[k] += v

    return replaced


def clone_all_buffers(module, prefix=""):
    """Clone all registered buffers to remove inference taint."""
    count = 0
    for name, buf in module.named_buffers(recurse=False):
        if buf is not None:
            module.register_buffer(name, buf.data.clone(), persistent=False)
            count += 1
    for child_name, child in module.named_children():
        count += clone_all_buffers(child, f"{prefix}.{child_name}" if prefix else child_name)
    return count


# ---------------------------------------------------------------------------
# Image + caption dataset
# ---------------------------------------------------------------------------

class ImageCaptionDataset(Dataset):
    """Loads images + .txt sidecar captions from a folder."""

    def __init__(self, image_dir, resolution=512, caption_ext=".txt", center_crop=True):
        self.image_dir = Path(image_dir)
        self.resolution = resolution
        self.caption_ext = caption_ext
        self.samples = []

        for f in sorted(self.image_dir.iterdir()):
            if f.suffix.lower() in IMAGE_EXTENSIONS:
                caption_file = f.with_suffix(caption_ext)
                caption = ""
                if caption_file.exists():
                    caption = caption_file.read_text(encoding="utf-8").strip()
                self.samples.append({"image_path": str(f), "caption": caption})

        # Build image transform
        tfms = [transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BICUBIC)]
        if center_crop:
            tfms.append(transforms.CenterCrop(resolution))
        tfms.append(transforms.ToTensor())  # [0,1]
        self.transform = transforms.Compose(tfms)

        logger.info(f"Found {len(self.samples)} images in {image_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img = Image.open(sample["image_path"]).convert("RGB")
        img_tensor = self.transform(img)  # [3, H, W] in [0, 1]
        return {
            "raw_image": img_tensor,            # [0, 1] for DINO/LPIPS
            "x": img_tensor * 2.0 - 1.0,        # [-1, 1] for training target
            "caption": sample["caption"],
        }


def collate_image_caption(batch):
    """Collate images; keep captions as list of strings."""
    return {
        "raw_image": torch.stack([b["raw_image"] for b in batch]),
        "x": torch.stack([b["x"] for b in batch]),
        "caption": [b["caption"] for b in batch],
    }


# ---------------------------------------------------------------------------
# Main training node
# ---------------------------------------------------------------------------

class FL_PixelGen_Train:
    """Train LoRA adapters on PixelGen using REPA (Representation Alignment) training.

    Uses 4 losses: flow matching velocity, cosine feature alignment,
    LPIPS perceptual, and DINO multi-layer feature matching.
    """

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("lora_path", "status")
    FUNCTION = "train"
    CATEGORY = "FL/PixelGen/Training"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("PIXELGEN_MODEL",),
                "text_encoder": ("PIXELGEN_TEXT_ENCODER",),
                "config": ("PIXELGEN_TRAINING_CONFIG",),
                "image_dir": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "Path to images folder with .txt caption sidecars",
                }),
                "lora_name": ("STRING", {
                    "default": "my_pixelgen_lora",
                    "multiline": False,
                }),
                "resolution": ("INT", {"default": 512, "min": 128, "max": 1024, "step": 32}),
            },
            "optional": {
                "caption_ext": ("STRING", {"default": ".txt", "multiline": False}),
                "resume_from": ("STRING", {"default": "", "multiline": False}),
                "validation_prompt": ("STRING", {
                    "default": "A high quality photograph",
                    "multiline": True,
                    "placeholder": "Prompt for validation image at each checkpoint",
                }),
                "validation_steps": ("INT", {"default": 20, "min": 5, "max": 50}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    @torch.inference_mode(False)
    def train(self, model, text_encoder, config, image_dir, lora_name="my_pixelgen_lora",
              resolution=512, caption_ext=".txt", resume_from="",
              validation_prompt="A high quality photograph", validation_steps=20,
              unique_id=None):
        logger.info(f"Starting PixelGen REPA LoRA training: {lora_name}")

        lora_config = config["lora"]
        training_config = config["training"]
        repa_config = config["repa"]

        device = model["device"]
        dtype = model["dtype"]

        # Sanitize output name
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in lora_name).strip("_") or "my_lora"
        output_dir = Path(training_config.output_dir) / safe_name
        output_dir.mkdir(parents=True, exist_ok=True)

        send_training_update(unique_id, {"type": "status", "message": "Loading dataset..."})

        # ---------------------------------------------------------------
        # Phase 1: Load dataset + pre-encode captions
        # ---------------------------------------------------------------
        dataset = ImageCaptionDataset(image_dir, resolution, caption_ext)
        if len(dataset) == 0:
            return ("", "Error: No images found in dataset directory")

        # Pre-encode all captions with the text encoder
        conditioner = text_encoder["conditioner"]
        send_training_update(unique_id, {"type": "status", "message": "Pre-encoding captions..."})

        encoded_conditions = []
        with torch.no_grad():
            for i, sample in enumerate(dataset.samples):
                caption = sample["caption"]
                cond, uncond = conditioner(
                    [caption] if caption else [""],
                    {"negative_prompt": ""},
                )
                encoded_conditions.append({
                    "condition": cond.cpu(),
                    "uncondition": uncond.cpu(),
                })
                if (i + 1) % 10 == 0:
                    send_training_update(unique_id, {
                        "type": "status",
                        "message": f"Encoding captions... {i + 1}/{len(dataset)}",
                    })

        # Build a simple wrapper dataset with pre-encoded conditions
        class PreEncodedDataset(Dataset):
            def __init__(self, base_dataset, conditions):
                self.base = base_dataset
                self.conditions = conditions

            def __len__(self):
                return len(self.base)

            def __getitem__(self, idx):
                item = self.base[idx]
                conds = self.conditions[idx]
                return {
                    "x": item["x"],
                    "raw_image": item["raw_image"],
                    "condition": conds["condition"].squeeze(0),
                    "uncondition": conds["uncondition"].squeeze(0),
                }

        encoded_dataset = PreEncodedDataset(dataset, encoded_conditions)
        dataloader = DataLoader(
            encoded_dataset,
            batch_size=training_config.batch_size,
            shuffle=True,
            num_workers=0,
            drop_last=False,
        )

        # ---------------------------------------------------------------
        # Phase 2: Prepare denoiser for training
        # ---------------------------------------------------------------
        send_training_update(unique_id, {"type": "status", "message": "Preparing model for training..."})

        # Deep copy the denoiser to avoid modifying the cached inference model
        denoiser = copy.deepcopy(model["denoiser"])

        # Remove inference tensor taint
        logger.info("Replacing inference-tainted modules with fresh PyTorch modules...")
        replaced = replace_inference_modules(denoiser, device, dtype)
        logger.info(f"Replaced modules: {replaced}")

        buffers_cloned = clone_all_buffers(denoiser)
        logger.info(f"Cloned {buffers_cloned} buffers")

        # Inject LoRA
        send_training_update(unique_id, {"type": "status", "message": "Injecting LoRA adapters..."})

        try:
            from peft import get_peft_model, LoraConfig

            peft_config = LoraConfig(
                r=lora_config.r,
                lora_alpha=lora_config.alpha,
                lora_dropout=lora_config.dropout,
                target_modules=lora_config.target_modules,
                bias=lora_config.bias,
            )

            denoiser = denoiser.to(device).to(dtype)
            denoiser = get_peft_model(denoiser, peft_config)
            denoiser.train()

            # Freeze all non-LoRA params
            for name, param in denoiser.named_parameters():
                if "lora_" in name.lower():
                    param.requires_grad = True
                else:
                    param.requires_grad = False

            trainable_params = sum(p.numel() for p in denoiser.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in denoiser.parameters())
            logger.info(f"LoRA injected: {trainable_params:,} / {total_params:,} trainable "
                        f"({100 * trainable_params / total_params:.2f}%)")

        except ImportError:
            return ("", "Error: PEFT not installed. Run: pip install peft")
        except Exception as e:
            logger.exception("Failed to inject LoRA")
            return ("", f"Error injecting LoRA: {e}")

        # ---------------------------------------------------------------
        # Phase 3: Initialize REPA components
        # ---------------------------------------------------------------
        send_training_update(unique_id, {"type": "status", "message": "Initializing REPA losses..."})

        # DINOv2 encoder (frozen, for feature alignment losses)
        # We build it manually to avoid torch.compile which can conflict with
        # ComfyUI's execution context and autograd during training.
        import timm
        from torchvision.transforms import Normalize
        from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

        class DINOv2Uncompiled(nn.Module):
            """DINOv2 feature extractor without torch.compile for ComfyUI compat."""
            def __init__(self, base_patch_size=16):
                super().__init__()
                self.encoder = torch.hub.load(
                    "facebookresearch/dinov2", "dinov2_vitb14",
                )
                self.encoder.head = nn.Identity()
                self.patch_size = self.encoder.patch_embed.patch_size
                self.base_patch_size = base_patch_size

            @torch.no_grad()
            def get_intermediate_feats(self, x, n=None, resize=True):
                if n is None:
                    n = [11]
                b, c, h, w = x.shape
                x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
                if resize:
                    th = int(14 * h / self.base_patch_size)
                    tw = int(14 * w / self.base_patch_size)
                    x = nn.functional.interpolate(x, (th, tw), mode="bicubic")
                return self.encoder.get_intermediate_layers(x, n=n)

        dino_encoder = DINOv2Uncompiled(base_patch_size=16)
        dino_encoder = dino_encoder.to(device).to(torch.bfloat16)
        dino_encoder.eval()
        for p in dino_encoder.parameters():
            p.requires_grad = False

        # LPIPS loss (frozen)
        import lpips as lpips_lib
        lpips_fn = lpips_lib.LPIPS(net="vgg").to(device).eval()
        for p in lpips_fn.parameters():
            p.requires_grad = False

        # Projection head for cosine alignment (trainable)
        denoiser_hidden = model["denoiser"].hidden_size  # 1536 for XXL
        proj_dim = 256  # bottleneck_dim from config
        proj_head = nn.Sequential(
            nn.Linear(denoiser_hidden, proj_dim),
            nn.SiLU(),
            nn.Linear(proj_dim, proj_dim),
            nn.SiLU(),
            nn.Linear(proj_dim, 768),  # DINOv2 vitb14 output dim
        ).to(device).to(dtype)

        # Flow matching scheduler
        from src.diffusion.flow_matching.scheduling import LinearScheduler
        scheduler = LinearScheduler()

        # ---------------------------------------------------------------
        # Phase 4: Setup optimizer and LR schedule
        # ---------------------------------------------------------------
        trainable_param_list = (
            list(filter(lambda p: p.requires_grad, denoiser.parameters()))
            + list(proj_head.parameters())
        )
        logger.info(f"Optimizer params: {len(trainable_param_list)} groups")

        optimizer_kwargs = {
            "lr": training_config.learning_rate,
            "weight_decay": training_config.weight_decay,
        }
        if str(device) == "cuda":
            optimizer_kwargs["fused"] = True
        optimizer = AdamW(trainable_param_list, **optimizer_kwargs)

        steps_per_epoch = max(1, math.ceil(len(dataloader) / training_config.gradient_accumulation_steps))
        total_steps = steps_per_epoch * training_config.max_epochs

        warmup_scheduler = LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0,
            total_iters=training_config.warmup_steps,
        )
        main_scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=max(1, total_steps - training_config.warmup_steps),
            eta_min=training_config.learning_rate * 0.01,
        )
        lr_scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[training_config.warmup_steps],
        )

        # Seed
        torch.manual_seed(training_config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(training_config.seed)

        # ---------------------------------------------------------------
        # Phase 5: Training loop
        # ---------------------------------------------------------------
        global_step = 0
        start_epoch = 0
        loss_history = []
        final_checkpoint = str(output_dir / "final")

        # Resume if specified — load adapter weights, proj head, optimizer, scheduler
        if resume_from and os.path.exists(resume_from):
            try:
                resume_dir = Path(resume_from)
                # Load LoRA adapter weights
                adapter_safetensors = resume_dir / "adapter" / "adapter_model.safetensors"
                if adapter_safetensors.exists():
                    from safetensors.torch import load_file as safe_load
                    adapter_state = safe_load(str(adapter_safetensors), device=str(device))
                    # Map saved keys to current PEFT model keys
                    current_state = denoiser.state_dict()
                    loaded_adapter = 0
                    for key, tensor in adapter_state.items():
                        # Saved keys: base_model.model.X.lora_A.weight
                        if key in current_state:
                            current_state[key].copy_(tensor.to(current_state[key].dtype))
                            loaded_adapter += 1
                    logger.info(f"Loaded {loaded_adapter} adapter weight tensors from checkpoint")
                # Load projection head weights
                proj_path = resume_dir / "proj_head.pt"
                if proj_path.exists():
                    proj_state = torch.load(str(proj_path), map_location=device)
                    proj_head.load_state_dict(proj_state)
                    logger.info("Loaded projection head from checkpoint")
                # Load training state (optimizer, scheduler, epoch, step)
                state = self._load_checkpoint(resume_from, optimizer, lr_scheduler, device)
                start_epoch = state.get("epoch", 0)
                global_step = state.get("global_step", 0)
                logger.info(f"Resumed from epoch {start_epoch}, step {global_step}")
            except Exception as e:
                logger.warning(f"Could not resume: {e}")
                import traceback
                traceback.print_exc()

        send_training_update(unique_id, {
            "type": "status",
            "message": f"Starting training: {training_config.max_epochs} epochs, "
                       f"{len(dataset)} images",
        })

        pbar = ProgressBar(total_steps) if ProgressBar else None
        cached_percept_weight = 1.0

        with torch.inference_mode(False):
            with torch.enable_grad():
                accumulation_step = 0
                accumulated_loss = 0.0
                optimizer.zero_grad(set_to_none=True)

                for epoch in range(start_epoch, training_config.max_epochs):
                    epoch_loss = 0.0
                    num_updates = 0

                    for batch in dataloader:
                        x = batch["x"].to(device, dtype=dtype)
                        raw_image = batch["raw_image"].to(device, dtype=dtype)
                        condition = batch["condition"].to(device, dtype=dtype)
                        uncondition = batch["uncondition"].to(device, dtype=dtype)
                        bsz = x.shape[0]

                        # CFG dropout: randomly replace condition with uncondition
                        if repa_config.cfg_dropout > 0:
                            mask = torch.rand(bsz, device=device) < repa_config.cfg_dropout
                            mask = mask.view(-1, *([1] * (condition.dim() - 1))).to(dtype)
                            condition = condition * (1 - mask) + uncondition * mask

                        # Sample timestep
                        base_t = torch.rand(bsz, device=device, dtype=torch.float32)
                        t = base_t / (base_t + (1 - base_t) * repa_config.timeshift)

                        # Noise and interpolate
                        noise = torch.randn_like(x)
                        alpha = scheduler.alpha(t)
                        sigma = scheduler.sigma(t)
                        x_t = alpha * x + noise * sigma

                        # Target velocity
                        t_eps = 0.05
                        v_t = (x - x_t) / (1 - t.view(-1, 1, 1, 1)).clamp_min(t_eps)

                        # Forward with intermediate feature extraction
                        try:
                            with torch.autocast(device_type="cuda", dtype=dtype):
                                pred_img, src_feature = denoiser(
                                    x_t, t, condition, return_layer=repa_config.align_layer,
                                )

                                # Velocity prediction
                                pred_v = (pred_img - x_t) / (1 - t.view(-1, 1, 1, 1)).clamp_min(t_eps)

                                # 1. Flow matching loss
                                fm_loss = ((pred_v - v_t) ** 2).mean()

                                # 2. Cosine feature alignment loss
                                proj_feat = proj_head(src_feature)
                                with torch.no_grad():
                                    dst_feats = dino_encoder.get_intermediate_feats(
                                        raw_image, n=repa_config.dino_layers,
                                    )
                                cos_loss = (1 - F.cosine_similarity(
                                    proj_feat, dst_feats[-1], dim=-1,
                                )).mean()

                                # Noise gating mask for perceptual losses
                                if repa_config.noise_gating_threshold > 0:
                                    percept_mask = (t >= repa_config.noise_gating_threshold).float().view(bsz, -1)
                                else:
                                    percept_mask = None

                                # 3. LPIPS loss
                                if percept_mask is not None:
                                    lpips_val = (lpips_fn(pred_img, x).view(bsz, -1) * percept_mask).mean(dim=1)
                                    lpips_val = lpips_val.sum() / (percept_mask.sum() + 1e-6)
                                else:
                                    lpips_val = lpips_fn(pred_img, x).mean()

                                # 4. DINO multi-layer feature loss
                                raw_pred = (pred_img + 1) / 2  # to [0, 1]
                                pred_feats = dino_encoder.get_intermediate_feats(
                                    raw_pred, n=repa_config.dino_layers,
                                )
                                dino_loss = 0.0
                                for pf, gf in zip(pred_feats, dst_feats):
                                    if percept_mask is not None:
                                        pm = percept_mask.unsqueeze(-1)
                                        cs = (F.cosine_similarity(pf, gf, dim=-1).unsqueeze(-1) * pm).mean()
                                        cs = cs / (pm.mean() + 1e-6)
                                        dino_loss += (1 - cs)
                                    else:
                                        dino_loss += (1 - F.cosine_similarity(pf, gf, dim=-1).mean())
                                dino_loss = dino_loss / max(len(pred_feats), 1)

                                # Combined perceptual loss
                                percept_loss = (
                                    repa_config.lpips_weight * lpips_val
                                    + repa_config.dino_weight * dino_loss
                                )

                                # Total loss
                                total_loss = (
                                    fm_loss
                                    + repa_config.feat_loss_weight * cos_loss
                                    + repa_config.percept_ratio * cached_percept_weight * percept_loss
                                )

                            # Backward
                            loss = total_loss.float()

                        except Exception as e:
                            logger.warning(f"Forward pass error: {e}")
                            import traceback
                            traceback.print_exc()
                            continue

                        scaled_loss = loss / training_config.gradient_accumulation_steps
                        scaled_loss.backward()
                        accumulated_loss += loss.item()
                        accumulation_step += 1

                        if accumulation_step >= training_config.gradient_accumulation_steps:
                            torch.nn.utils.clip_grad_norm_(
                                trainable_param_list, training_config.max_grad_norm,
                            )
                            optimizer.step()
                            lr_scheduler.step()
                            optimizer.zero_grad(set_to_none=True)
                            global_step += 1

                            avg_step_loss = accumulated_loss / accumulation_step
                            epoch_loss += avg_step_loss
                            num_updates += 1

                            loss_history.append({
                                "step": global_step,
                                "loss": avg_step_loss,
                                "fm_loss": fm_loss.item(),
                                "cos_loss": cos_loss.item(),
                            })

                            send_training_update(unique_id, {
                                "type": "progress",
                                "epoch": epoch + 1,
                                "total_epochs": training_config.max_epochs,
                                "step": global_step,
                                "loss": avg_step_loss,
                                "fm_loss": fm_loss.item(),
                                "cos_loss": cos_loss.item(),
                                "lr": lr_scheduler.get_last_lr()[0],
                                "loss_history": loss_history,
                            })

                            if pbar:
                                pbar.update(1)

                            accumulated_loss = 0.0
                            accumulation_step = 0

                    # Flush remaining accumulated gradients at epoch end
                    if accumulation_step > 0:
                        torch.nn.utils.clip_grad_norm_(
                            trainable_param_list, training_config.max_grad_norm,
                        )
                        optimizer.step()
                        lr_scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                        global_step += 1

                        avg_step_loss = accumulated_loss / accumulation_step
                        epoch_loss += avg_step_loss
                        num_updates += 1

                        if pbar:
                            pbar.update(1)

                        accumulated_loss = 0.0
                        accumulation_step = 0

                    avg_loss = epoch_loss / max(num_updates, 1)
                    logger.info(f"Epoch {epoch + 1}/{training_config.max_epochs} | Loss: {avg_loss:.6f}")

                    # Save checkpoint + validation inference
                    if (epoch + 1) % training_config.save_every_n_epochs == 0:
                        ckpt_dir = output_dir / f"checkpoint-epoch-{epoch + 1}"
                        self._save_checkpoint(
                            denoiser, proj_head, optimizer, lr_scheduler,
                            epoch + 1, global_step, ckpt_dir,
                        )
                        final_checkpoint = str(ckpt_dir)

                        # Run validation inference
                        val_image_b64 = None
                        if validation_prompt:
                            try:
                                val_image_b64 = self._run_validation(
                                    denoiser, conditioner, device, dtype,
                                    validation_prompt, resolution,
                                    validation_steps, epoch, ckpt_dir,
                                )
                            except Exception as e:
                                logger.warning(f"Validation inference failed: {e}")

                        ckpt_update = {
                            "type": "checkpoint",
                            "epoch": epoch + 1,
                            "checkpoint_path": final_checkpoint,
                            "loss": avg_loss,
                        }
                        if val_image_b64:
                            ckpt_update["validation_image"] = val_image_b64
                        send_training_update(unique_id, ckpt_update)

                # Save final checkpoint
                final_dir = output_dir / "final"
                self._save_checkpoint(
                    denoiser, proj_head, optimizer, lr_scheduler,
                    training_config.max_epochs, global_step, final_dir,
                )
                final_checkpoint = str(final_dir)

        # Cleanup
        try:
            if hasattr(denoiser, "merge_and_unload"):
                denoiser = denoiser.merge_and_unload()
                denoiser.eval()
        except Exception as e:
            logger.warning(f"Failed to unwrap PEFT: {e}")

        send_training_update(unique_id, {
            "type": "complete",
            "final_path": final_checkpoint,
            "total_epochs": training_config.max_epochs,
            "final_loss": avg_loss if "avg_loss" in dir() else 0.0,
        })

        status = f"Training complete! Final checkpoint: {final_checkpoint}"
        logger.info(status)
        return (final_checkpoint, status)

    # -------------------------------------------------------------------
    # Checkpoint helpers
    # -------------------------------------------------------------------

    def _save_checkpoint(self, model, proj_head, optimizer, scheduler,
                         epoch, global_step, checkpoint_dir):
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        adapter_dir = checkpoint_dir / "adapter"
        adapter_dir.mkdir(exist_ok=True)

        try:
            from peft import get_peft_model_state_dict
            from safetensors.torch import save_file

            peft_state_dict = get_peft_model_state_dict(model)

            # Fix double base_model.model. prefix
            fixed = {}
            for key, value in peft_state_dict.items():
                new_key = key
                while "base_model.model.base_model.model." in new_key:
                    new_key = new_key.replace(
                        "base_model.model.base_model.model.",
                        "base_model.model.", 1,
                    )
                fixed[new_key] = value

            save_file(fixed, str(adapter_dir / "adapter_model.safetensors"))

            # Save adapter config
            if hasattr(model, "peft_config"):
                cfg = model.peft_config.get("default", list(model.peft_config.values())[0])
                cfg_dict = cfg.to_dict() if hasattr(cfg, "to_dict") else {}
                for k, v in cfg_dict.items():
                    if isinstance(v, set):
                        cfg_dict[k] = sorted(list(v))
                with open(adapter_dir / "adapter_config.json", "w") as f:
                    json.dump(cfg_dict, f, indent=2)

            logger.info(f"Saved LoRA adapter ({len(fixed)} keys) to {adapter_dir}")

        except Exception as e:
            logger.warning(f"Could not save adapter: {e}")
            import traceback
            traceback.print_exc()

        # Save projection head
        torch.save(proj_head.state_dict(), str(checkpoint_dir / "proj_head.pt"))

        # Save training state
        torch.save({
            "epoch": epoch,
            "global_step": global_step,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }, str(checkpoint_dir / "training_state.pt"))

        logger.info(f"Saved checkpoint to {checkpoint_dir}")

    def _run_validation(self, denoiser, conditioner, device, dtype,
                        prompt, resolution, num_steps, epoch, save_dir):
        """Run a quick inference sample and return base64 PNG."""
        import base64
        from io import BytesIO
        from src.diffusion.flow_matching.adam_sampling import AdamLMSamplerJiT
        from src.diffusion.flow_matching.scheduling import LinearScheduler
        from src.diffusion.base.guidance import simple_guidance_fn
        from src.models.autoencoder.pixel import PixelAE
        from src.models.autoencoder.base import fp2uint8

        logger.info(f"Running validation inference (epoch {epoch + 1})...")
        was_training = denoiser.training
        denoiser.eval()

        try:
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                # Encode validation prompt
                condition, uncondition = conditioner(
                    [prompt], {"negative_prompt": ""},
                )

                # Deterministic noise (same seed per epoch for comparison)
                gen = torch.Generator(device="cpu").manual_seed(epoch + 42)
                noise = torch.randn(
                    (1, 3, resolution, resolution),
                    device="cpu", dtype=torch.float32, generator=gen,
                ).to(device)

                # Sample
                sampler = AdamLMSamplerJiT(
                    order=2, scheduler=LinearScheduler(),
                    guidance_fn=simple_guidance_fn,
                    num_steps=num_steps, guidance=4.0, timeshift=3.0,
                )
                samples, _ = sampler(
                    denoiser, noise, condition, uncondition,
                    return_x_trajs=True,
                )

                # Decode
                vae = PixelAE()
                samples = vae.decode(samples)
                samples = fp2uint8(samples)  # [1,C,H,W] uint8

            # Convert to PIL and save
            img_np = samples[0].permute(1, 2, 0).cpu().numpy()  # [H,W,3] uint8
            pil_img = Image.fromarray(img_np, "RGB")

            # Save to disk
            save_path = Path(save_dir) / f"validation_epoch_{epoch + 1}.png"
            pil_img.save(str(save_path))
            logger.info(f"Saved validation image: {save_path}")

            # Encode to base64
            buf = BytesIO()
            pil_img.save(buf, format="PNG")
            img_b64 = f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"
            return img_b64

        finally:
            if was_training:
                denoiser.train()

    def _load_checkpoint(self, checkpoint_dir, optimizer, scheduler, device):
        checkpoint_dir = Path(checkpoint_dir)
        state_path = checkpoint_dir / "training_state.pt"
        if state_path.exists():
            state = torch.load(state_path, map_location=device)
            if optimizer is not None and "optimizer_state_dict" in state:
                optimizer.load_state_dict(state["optimizer_state_dict"])
            if scheduler is not None and "scheduler_state_dict" in state:
                scheduler.load_state_dict(state["scheduler_state_dict"])
            return state
        return {}
