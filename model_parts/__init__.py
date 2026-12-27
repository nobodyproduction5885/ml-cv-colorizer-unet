"""Model components for the grayscale-to-RGB baseline."""

from .unet import GrayToColorUNet, count_trainable_parameters

__all__ = ["GrayToColorUNet", "count_trainable_parameters"]
