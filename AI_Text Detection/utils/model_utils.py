"""
Utility functions for LLM detection models.

The detection task uses 0 for machine_text and 1 for human_text.  Any score
written to the submission file must therefore mean P(human_text).
"""


def adjust_prediction_score(pred_label, pred_score, model_type=None):
    label = str(pred_label).lower()
    score = float(pred_score)

    human_labels = {"label_1", "1", "human", "human_text", "real"}
    machine_labels = {"label_0", "0", "machine", "machine_text", "ai", "fake"}

    if label in human_labels:
        return score
    if label in machine_labels:
        return 1.0 - score
    return score
