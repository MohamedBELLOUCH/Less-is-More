"""Compatibility names for the project's single fixed learning metric."""
from .learning_performance import LEARNING_PERFORMANCE_DEFINITION, metrics_from_history
from .paper_metrics import class_paper_metrics


cosmic_metrics_from_history = metrics_from_history
class_cosmic_metrics = class_paper_metrics
