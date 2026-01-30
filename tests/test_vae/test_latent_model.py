import torch
from rockml.models.facies_classifiers.vae.latent_classifier_model import LatentClassifier


def test_latent_classifier_forward_shape_and_grad():
    B = 4
    latent_size = 16
    n_classes = 5

    model = LatentClassifier(latent_size=latent_size, n_classes=n_classes, hidden=32, dropout=0.1)

    z = torch.randn(B, latent_size, requires_grad=True)
    logits = model(z)

    assert logits.shape == (B, n_classes), f"Expected {(B, n_classes)}, got {tuple(logits.shape)}"
