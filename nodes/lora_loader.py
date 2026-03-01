"""FL PixelGen LoRA Loader node — apply trained LoRA adapters for inference."""

import copy
import logging
import os
from pathlib import Path

import torch

logger = logging.getLogger("FL_PixelGen")


def _find_adapter_dir(lora_path: str) -> str:
    """Resolve the adapter directory from a user-provided path.

    Accepted inputs:
      - Direct path to adapter_model.safetensors
      - Path to the adapter/ directory
      - Path to a checkpoint directory containing adapter/
      - Path to a lora_name output directory (picks latest checkpoint or final/)
    """
    p = Path(lora_path)

    # Direct file
    if p.is_file() and p.name == "adapter_model.safetensors":
        return str(p.parent)

    # adapter/ directory itself
    if p.is_dir() and (p / "adapter_model.safetensors").exists():
        return str(p)

    # Checkpoint dir with adapter/ subfolder
    if p.is_dir() and (p / "adapter" / "adapter_model.safetensors").exists():
        return str(p / "adapter")

    # Top-level output dir — look for final/ first, then latest checkpoint
    if p.is_dir():
        final = p / "final" / "adapter"
        if (final / "adapter_model.safetensors").exists():
            return str(final)
        # Find latest checkpoint-epoch-N
        ckpts = sorted(
            [d for d in p.iterdir() if d.is_dir() and d.name.startswith("checkpoint-epoch-")],
            key=lambda d: int(d.name.split("-")[-1]) if d.name.split("-")[-1].isdigit() else 0,
            reverse=True,
        )
        for ckpt in ckpts:
            adapter = ckpt / "adapter"
            if (adapter / "adapter_model.safetensors").exists():
                return str(adapter)

    raise FileNotFoundError(
        f"Could not find adapter_model.safetensors in or under: {lora_path}"
    )


class FL_PixelGen_LoraLoader:
    """Load and apply a trained LoRA adapter to a PixelGen model for inference."""

    RETURN_TYPES = ("PIXELGEN_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_lora"
    CATEGORY = "FL/PixelGen"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("PIXELGEN_MODEL",),
                "lora_path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "Path to LoRA checkpoint (folder or .safetensors)",
                }),
            },
            "optional": {
                "strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                }),
            },
        }

    def load_lora(self, model, lora_path, strength=1.0):
        if not lora_path or not lora_path.strip():
            logger.info("No LoRA path specified, returning base model")
            return (model,)

        device = model["device"]
        dtype = model["dtype"]

        # Resolve adapter directory
        adapter_dir = _find_adapter_dir(lora_path.strip())
        logger.info(f"Loading LoRA adapter from: {adapter_dir}")

        # Deep copy denoiser to avoid modifying the cached base model
        denoiser = copy.deepcopy(model["denoiser"])
        denoiser = denoiser.to(device=device, dtype=dtype)

        # Load adapter weights
        from safetensors.torch import load_file
        adapter_path = os.path.join(adapter_dir, "adapter_model.safetensors")
        lora_state_dict = load_file(adapter_path, device=str(device))

        # Apply LoRA weights directly to the denoiser
        # The saved keys follow PEFT convention: base_model.model.<path>.lora_A.weight etc.
        # We need to map them to the denoiser's parameter names and apply as low-rank updates.
        applied = 0
        skipped = []

        # Build a map of module paths to modules for quick lookup
        module_map = dict(denoiser.named_modules())

        # Group LoRA keys by target module
        lora_pairs = {}  # target_path -> {"lora_A": tensor, "lora_B": tensor}
        for key, tensor in lora_state_dict.items():
            # Strip PEFT prefix: base_model.model.X.lora_A.weight -> X.lora_A.weight
            clean_key = key
            if clean_key.startswith("base_model.model."):
                clean_key = clean_key[len("base_model.model."):]

            # Parse: <module_path>.lora_A.weight or <module_path>.lora_B.weight
            if ".lora_A." in clean_key:
                module_path = clean_key.rsplit(".lora_A.", 1)[0]
                lora_pairs.setdefault(module_path, {})["lora_A"] = tensor.to(dtype=dtype)
            elif ".lora_B." in clean_key:
                module_path = clean_key.rsplit(".lora_B.", 1)[0]
                lora_pairs.setdefault(module_path, {})["lora_B"] = tensor.to(dtype=dtype)

        # Apply each LoRA pair: W' = W + strength * (B @ A)
        for module_path, pair in lora_pairs.items():
            if "lora_A" not in pair or "lora_B" not in pair:
                skipped.append(module_path)
                continue

            # Find the target module
            if module_path not in module_map:
                skipped.append(module_path)
                continue

            target = module_map[module_path]
            if not hasattr(target, "weight"):
                skipped.append(module_path)
                continue

            lora_A = pair["lora_A"]
            lora_B = pair["lora_B"]

            # Compute the low-rank update: delta_W = B @ A  (shapes: B=[out,r], A=[r,in])
            delta = (lora_B @ lora_A) * strength

            with torch.no_grad():
                target.weight.add_(delta.to(target.weight.dtype))

            applied += 1

        if skipped:
            logger.warning(f"Skipped {len(skipped)} LoRA modules (not found in denoiser): {skipped[:5]}")

        logger.info(f"Applied LoRA to {applied} modules (strength={strength})")

        denoiser.eval()

        result = {
            "denoiser": denoiser,
            "device": device,
            "dtype": dtype,
            "model_name": model.get("model_name", "unknown") + f"+lora({strength})",
        }
        return (result,)
