"""FL PixelGen Model Loader node."""

import logging

from comfy.utils import ProgressBar
from ..modules.loader import PixelGenLoader
from ..modules.model_info import MODEL_CONFIGS, AVAILABLE_MODELS, get_available_devices, get_dtype_options

logger = logging.getLogger("FL_PixelGen")


class FL_PixelGen_ModelLoader:
    """Load a PixelGen denoiser model from checkpoint."""

    RETURN_TYPES = ("PIXELGEN_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_model"
    CATEGORY = "FL/PixelGen"

    @classmethod
    def INPUT_TYPES(cls):
        model_names = list(MODEL_CONFIGS.keys()) + list(AVAILABLE_MODELS.keys())
        if not model_names:
            model_names = ["PixNerd-XXL-P16-T2I"]
        return {
            "required": {
                "model_name": (model_names, {"tooltip": "PixelGen model to load."}),
                "device": (get_available_devices(), {"default": "cuda"}),
                "dtype": (get_dtype_options(), {"default": "bfloat16"}),
            },
            "optional": {
                "force_reload": ("BOOLEAN", {"default": False}),
            },
        }

    def load_model(self, model_name, device, dtype, force_reload=False):
        pbar = ProgressBar(2)

        pbar.update_absolute(0, 2)
        model = PixelGenLoader.load_model(
            model_name=model_name,
            device=device,
            dtype=dtype,
            force_reload=force_reload,
        )
        pbar.update_absolute(2, 2)

        logger.info(f"PixelGen model loaded: {model_name} on {device} ({dtype})")
        return (model,)
