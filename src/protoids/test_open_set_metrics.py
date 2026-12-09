import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from protoids.train_protoids import evaluate_open_set


class _StubModel:
    def __init__(self, unknown_class_index=2):
        self.unknown_class_index = unknown_class_index

    def eval(self):
        return self

    def __call__(self, x):
        return x, x, None, torch.zeros(x.size(0), 3)

    def predict_class(self, emb):
        return torch.zeros(emb.size(0), dtype=torch.long), emb[:, 0]

    def predict_unknown(self, emb, threshold):
        dists = emb[:, 0]
        preds = torch.where(dists > threshold,
                            torch.full_like(dists, self.unknown_class_index, dtype=torch.long),
                            torch.zeros_like(dists, dtype=torch.long))
        return preds.long(), dists


def _loader(rows):
    X = torch.tensor([[float(d), 0.0] for d in rows])
    y = torch.zeros(len(rows), dtype=torch.long)
    return [(X, y)]


def test_open_set_metrics_counts_and_rates():
    model = _StubModel(unknown_class_index=2)
    known = _loader([0.1, 0.1, 0.1, 10.0])
    unknown = _loader([10.0, 10.0, 10.0, 0.1])
    m = evaluate_open_set(model, known, unknown, torch.device('cpu'), threshold=1.0)
    assert m['known_samples_correctly_accepted'] == 3
    assert m['known_samples_rejected_as_unknown'] == 1
    assert m['unknown_samples_correctly_rejected'] == 3
    assert m['unknown_samples_incorrectly_accepted'] == 1
    assert abs(m['krr'] - 0.25) < 1e-9
    assert abs(m['far'] - 0.25) < 1e-9
    assert abs(m['unknown_precision'] - 0.75) < 1e-9
    assert abs(m['unknown_recall'] - 0.75) < 1e-9
    assert abs(m['unknown_f1'] - 0.75) < 1e-9
    assert abs(m['auc_roc'] - 0.75) < 1e-9


def test_open_set_metrics_empty_unknown_loader():
    model = _StubModel(unknown_class_index=2)
    m = evaluate_open_set(model, _loader([0.1, 10.0]), [], torch.device('cpu'), threshold=1.0)
    assert m['known_samples_correctly_accepted'] == 1
    assert m['known_samples_rejected_as_unknown'] == 1
    assert m['unknown_samples_correctly_rejected'] == 0
    assert m['unknown_samples_incorrectly_accepted'] == 0
    assert m['unknown_recall'] == 0.0
    assert m['far'] == 0.0
    assert m['krr'] == 0.5
