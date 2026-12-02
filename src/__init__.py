"""Profundidade monocular para avaliação científica offline."""

from . import data
from . import evaluation
from . import models
from . import profiling
from . import robustness
from . import utils
from . import visualization
from .data import create_dataloader, create_dataset
from .evaluation import DepthEvaluator, MetricCalibrator
from .models import create_model
from .utils import get_device, load_config, set_seed, setup_logging

__version__ = "2.1.0"

__all__ = [
    "data", "evaluation", "models", "profiling", "robustness", "utils",
    "visualization", "create_model", "create_dataset", "create_dataloader",
    "DepthEvaluator", "MetricCalibrator", "load_config", "get_device",
    "set_seed", "setup_logging",
]
