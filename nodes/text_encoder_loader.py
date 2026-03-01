"""FL PixelGen Text Encoder Loader node."""

import logging

from comfy.utils import ProgressBar
from ..modules.loader import PixelGenLoader
from ..modules.model_info import TEXT_ENCODER_CONFIGS, get_available_devices

logger = logging.getLogger("FL_PixelGen")


class FL_PixelGen_TextEncoderLoader:
    """Load a Qwen3 text encoder for PixelGen conditioning."""

    RETURN_TYPES = ("PIXELGEN_TEXT_ENCODER",)
    RETURN_NAMES = ("text_encoder",)
    FUNCTION = "load_encoder"
    CATEGORY = "FL/PixelGen"

    @classmethod
    def INPUT_TYPES(cls):
        encoder_names = list(TEXT_ENCODER_CONFIGS.keys())
        if not encoder_names:
            encoder_names = ["Qwen/Qwen3-1.7B"]
        return {
            "required": {
                "model_name": (encoder_names, {"tooltip": "Qwen3 text encoder variant."}),
                "device": (get_available_devices(), {"default": "cuda"}),
            },
            "optional": {
                "force_reload": ("BOOLEAN", {"default": False}),
            },
        }

    def load_encoder(self, model_name, device, force_reload=False):
        pbar = ProgressBar(2)

        pbar.update_absolute(0, 2)
        encoder = PixelGenLoader.load_text_encoder(
            model_name=model_name,
            device=device,
            force_reload=force_reload,
        )
        pbar.update_absolute(2, 2)

        logger.info(f"Text encoder loaded: {model_name} on {device}")
        return (encoder,)
