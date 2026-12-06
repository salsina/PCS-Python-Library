"""pcs-annotator 2: Perceived Confidence Scoring for black-box LLMs (text and C code).

    from pcs_annotator import PCS
    from pcs_annotator.tasks import BugLocalization
    from pcs_annotator.backends import OpenAICompatible

    pcs = PCS(BugLocalization(), OpenAICompatible("anthropic/claude-haiku-5.5", max_tokens=160, temperature=None))
    r = pcs.predict(c_function)      # r.prediction (line), r.confidence
"""
from .core import Result, Weights, fit_joint, fit_single, majority, multi_predict, multi_scores, predict, scores
from .pcs import PCS, Collected

__version__ = "2.1.0"
__all__ = ["PCS", "Collected", "Result", "Weights", "fit_joint", "fit_single", "majority", "multi_predict",
           "multi_scores", "predict", "scores", "__version__"]
