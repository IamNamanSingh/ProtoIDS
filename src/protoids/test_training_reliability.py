import os
import sys
import tempfile

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from protoids.protoids_model import ProtoIDS
from protoids.training import (
    _validate_labels,
    classification_loss,
    compactness_loss,
    load_checkpoint_for_resume,
    train_protoids,
)
from protoids.train_protoids import validate_resume_checkpoint


def make_model():
    return ProtoIDS(input_dim=6, num_classes=4, embedding_dim=4,
                    num_prototypes_per_class=2, dropout_rate=0.0,
                    unknown_class_index=None)


def make_loader(n=16):
    X = torch.randn(n, 6)
    y = torch.randint(0, 4, (n,))
    return DataLoader(TensorDataset(X, y), batch_size=8, shuffle=False)


def test_validate_labels_accepts_known_range():
    _validate_labels(torch.tensor([0, 1, 3]), 4, 'test')


def test_validate_labels_rejects_unknown_index():
    with pytest.raises(ValueError):
        _validate_labels(torch.tensor([0, 4]), 4, 'test')


def test_validate_labels_rejects_negative():
    with pytest.raises(ValueError):
        _validate_labels(torch.tensor([-1, 0]), 4, 'test')


def test_classification_loss_rejects_unknown_label():
    dists = torch.rand(5, 4)
    labels = torch.tensor([0, 1, 2, 3, 4])
    with pytest.raises(ValueError):
        classification_loss(dists, labels)


def test_compactness_loss_rejects_unknown_label():
    model = make_model()
    emb = torch.randn(5, 4)
    emb = torch.nn.functional.normalize(emb, dim=1)
    labels = torch.tensor([0, 1, 2, 3, 4])
    with pytest.raises(ValueError):
        compactness_loss(emb, labels, model.prototype_layer, 4)


def test_checkpoint_roundtrip_and_resume(tmp_path):
    model = make_model()
    torch.manual_seed(0)
    train_protoids(model, make_loader(), make_loader(), torch.device('cpu'),
                   num_epochs=1, verbose=False, checkpoint_dir=str(tmp_path))
    ckpt_path = tmp_path / 'best_model.pth'
    assert ckpt_path.exists()

    ckpt = validate_resume_checkpoint(str(ckpt_path))
    for k in ('model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict',
              'epoch', 'protoids_args', 'rng_state'):
        assert k in ckpt

    fresh = make_model()
    opt = torch.optim.Adam(fresh.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=10)
    state = load_checkpoint_for_resume(ckpt, fresh, opt, sched, torch.device('cpu'))
    assert state['start_epoch'] == ckpt['epoch'] + 1
    assert state['best_val_loss'] == ckpt['best_val_loss']


def test_resume_missing_keys_rejected(tmp_path):
    bad = tmp_path / 'bad.pth'
    torch.save({'model_state_dict': {}}, bad)
    with pytest.raises(ValueError):
        validate_resume_checkpoint(str(bad))


def test_protoids_v1_rejected():
    path = os.path.join('experiments', 'models', 'protoids_v1', 'model.pth')
    with pytest.raises(ValueError):
        validate_resume_checkpoint(path)


def test_train_history_has_val_unknown_count(tmp_path):
    model = make_model()
    hist = train_protoids(model, make_loader(), make_loader(), torch.device('cpu'),
                          num_epochs=1, verbose=False, checkpoint_dir=str(tmp_path))
    assert hist['val_unknown_count'] == [0]
    assert len(hist['val_accuracy']) == 1


def test_resume_continues_epoch_numbering(tmp_path):
    model = make_model()
    torch.manual_seed(0)
    train_protoids(model, make_loader(), make_loader(), torch.device('cpu'),
                   num_epochs=1, verbose=False, checkpoint_dir=str(tmp_path))
    ckpt = validate_resume_checkpoint(str(tmp_path / 'best_model.pth'))

    fresh = make_model()
    opt = torch.optim.Adam(fresh.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=10)
    state = load_checkpoint_for_resume(ckpt, fresh, opt, sched, torch.device('cpu'))

    other = tmp_path / 'resumed'
    hist = train_protoids(fresh, make_loader(), make_loader(), torch.device('cpu'),
                          num_epochs=state['start_epoch'] + 1, verbose=False,
                          checkpoint_dir=str(other), start_epoch=state['start_epoch'],
                          best_val_loss=state['best_val_loss'], optimizer=opt, scheduler=sched)
    assert len(hist['val_loss']) == 1
    saved = torch.load(other / 'best_model.pth', map_location='cpu', weights_only=False)
    assert saved['epoch'] == state['start_epoch']
