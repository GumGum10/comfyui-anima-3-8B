from .loader import AnimaQwen35Loader
from .patches import install_pro52_model_detection
from .prompt import AnimaQwen35UnifiedPrompt

install_pro52_model_detection()

NODE_CLASS_MAPPINGS = {
    "AnimaQwen35Loader": AnimaQwen35Loader,
    "AnimaQwen35UnifiedPrompt": AnimaQwen35UnifiedPrompt,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AnimaQwen35Loader": "Load Qwen3.5 4B (Anima)",
    "AnimaQwen35UnifiedPrompt": "Qwen3.5 Unified Prompt (Anima)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

