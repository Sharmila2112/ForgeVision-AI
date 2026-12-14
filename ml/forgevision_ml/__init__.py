"""ForgeVision ML package: datasets, models, training, evaluation and inference adapters.

Imported by the backend for inference and by training scripts and notebooks
for everything else. Heavy dependencies (PyTorch) are imported only by the
modules that need them, so the backend can start without them.
"""

__version__ = "0.1.0"
