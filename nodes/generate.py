"""FL PixelGen Generate node — text-to-image via pixel-space diffusion."""

import logging

import torch
from PIL import Image
from comfy.utils import ProgressBar

logger = logging.getLogger("FL_PixelGen")


class FL_PixelGen_Generate:
    """Generate images from text using PixelGen pixel-space diffusion."""

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "generate"
    CATEGORY = "FL/PixelGen"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("PIXELGEN_MODEL",),
                "text_encoder": ("PIXELGEN_TEXT_ENCODER",),
                "prompt": ("STRING", {"default": "A beautiful landscape", "multiline": True}),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "width": ("INT", {"default": 512, "min": 128, "max": 1024, "step": 32}),
                "height": ("INT", {"default": 512, "min": 128, "max": 1024, "step": 32}),
                "steps": ("INT", {"default": 25, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 4.0, "min": 0.1, "max": 10.0, "step": 0.1}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 4}),
            },
            "optional": {
                "timeshift": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 5.0, "step": 0.1}),
                "solver_order": ("INT", {"default": 2, "min": 1, "max": 4}),
            },
        }

    def generate(self, model, text_encoder, prompt, negative_prompt,
                 width, height, steps, cfg, seed, batch_size,
                 timeshift=3.0, solver_order=2):
        from src.diffusion.flow_matching.adam_sampling import AdamLMSamplerJiT
        from src.diffusion.flow_matching.scheduling import LinearScheduler
        from src.diffusion.base.guidance import simple_guidance_fn
        from src.models.autoencoder.pixel import PixelAE
        from src.models.autoencoder.base import fp2uint8

        denoiser = model["denoiser"]
        device = model["device"]
        dtype = model["dtype"]
        conditioner = text_encoder["conditioner"]

        # Round to nearest multiple of 32
        width = width // 32 * 32
        height = height // 32 * 32

        # Create sampler
        sampler = AdamLMSamplerJiT(
            order=solver_order,
            scheduler=LinearScheduler(),
            guidance_fn=simple_guidance_fn,
            num_steps=steps,
            guidance=cfg,
            timeshift=timeshift,
        )

        # Generate noise
        generator = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(
            (batch_size, 3, height, width),
            device="cpu", dtype=torch.float32,
            generator=generator,
        ).to(device)

        # Encode text
        with torch.no_grad():
            condition, uncondition = conditioner(
                [prompt] * batch_size,
                {"negative_prompt": negative_prompt},
            )

        # Progress bar with per-step updates and live preview
        pbar = ProgressBar(steps)

        def preview_callback(step, x0, x, total_steps):
            # x0 is the predicted clean image [B, 3, H, W] in ~[-1, 1]
            # Convert first sample to PIL for preview
            preview_tensor = fp2uint8(x0[:1])  # [1, 3, H, W] uint8
            preview_np = preview_tensor[0].permute(1, 2, 0).cpu().numpy()  # [H, W, 3]
            pil_img = Image.fromarray(preview_np)
            pbar.update_absolute(step + 1, total_steps, ("JPEG", pil_img, 512))

        # Sample with live preview callback
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            samples, _ = sampler(
                denoiser, noise, condition, uncondition,
                return_x_trajs=True,
                callback=preview_callback,
            )

        # Decode (PixelAE is identity but handles normalization)
        vae = PixelAE()
        samples = vae.decode(samples)

        # Convert to ComfyUI IMAGE format: [B, H, W, C] float32 in [0, 1]
        samples = fp2uint8(samples)  # clamp(-1,1) → 0-255 uint8
        samples = samples.permute(0, 2, 3, 1).float() / 255.0  # [B,C,H,W] → [B,H,W,C]
        samples = samples.cpu()

        logger.info(f"Generated {batch_size} image(s) at {width}x{height}")
        return (samples,)
