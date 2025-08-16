"""
Patrones del sistema UranoCON LLM - REFACTORIZADO
"""

from .llm_handler import ManejadorPatronLLM
from .spanish_constructor import SpanishLanguageConstructor
from .overfitting_detector import OverfittingDetector
from .quantization import ModelQuantizer
from .pattern_systems import PatternSearchRegularizer, MultiWeightAttentionBias
from .fine_tuning import WeightedFineTuning, AdaptiveWeightManager, ContinuousFineTuning

__all__ = [
    'ManejadorPatronLLM',
    'SpanishLanguageConstructor',
    'OverfittingDetector',
    'ModelQuantizer',
    'PatternSearchRegularizer',
    'MultiWeightAttentionBias',
    'WeightedFineTuning',
    'AdaptiveWeightManager',
    'ContinuousFineTuning'
]
