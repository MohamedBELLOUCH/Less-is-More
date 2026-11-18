"""The four public stages used by every maintained experiment.

Importing this package performs no generation, training, backend setup, or I/O.
Protocols retain the existing experiments' scientific and persistence contracts.
See docs/experiment_pipeline.md for inputs, outputs, and the experiment map.
"""

from .generate import Generate
from .simulate import Simulate
from .evaluate import Evaluate
from .predict import Predict

__all__ = ['Generate', 'Simulate', 'Evaluate', 'Predict']
