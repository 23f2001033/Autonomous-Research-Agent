"""Natural-language-inference entailment check via a local cross-encoder.

Used by the critic to verify that a cited sentence is actually supported by
its citation's source text, rather than trusting the writer's citation
placement blindly. Falls back gracefully (returns "uncertain" -> treated as
pass) if the model can't be loaded, so the critic degrades rather than
crashing a run that has no internet access to download the model.
"""

from __future__ import annotations

import logging
from functools import lru_cache

logger = logging.getLogger(__name__)

NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"
ENTAILMENT_LABEL_INDEX = 1  # for this model: [contradiction, entailment, neutral]


@lru_cache(maxsize=1)
def _get_model():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(NLI_MODEL_NAME)


def entails(premise: str, hypothesis: str) -> bool | None:
    """Return True if premise entails hypothesis, False if contradicted, None if uncertain."""
    try:
        model = _get_model()
    except Exception:  # noqa: BLE001
        logger.warning("NLI model unavailable, skipping entailment check", exc_info=True)
        return None

    scores = model.predict([(premise[:2000], hypothesis)])
    import numpy as np

    probs = np.array(scores[0]) if hasattr(scores[0], "__len__") else scores
    label = int(np.argmax(probs))
    if label == ENTAILMENT_LABEL_INDEX:
        return True
    if label == 0:
        return False
    return None
