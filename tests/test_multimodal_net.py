import torch
from rockml.models.facies_classifiers import multimodal_net as fc


def test_multiscale_block_forward():
    batch_size = 2
    in_ch = 3
    out_ch = 16
    h, w = 256, 256

    block = fc.MultiScaleBlock(in_ch, out_ch)
    x = torch.randn(batch_size, in_ch, h, w)

    y = block(x)

    # 3 branches concatenated
    assert y.shape[1] == out_ch * 3, (
        f"Expected output channel {out_ch * 3}, got {y.shape[1]}"
    )


def test_multiscale_cnn_backbone_forward():
    batch_size = 2
    out_dim = 256
    h, w = 256, 256

    model = fc.MultiScaleCNNBackbone(out_dim=out_dim)
    x = torch.randn(batch_size, 3, h, w)

    y = model(x)

    assert y.shape == (
        batch_size, out_dim), f"Expected output shape {(batch_size, out_dim)}, got {y.shape}"


def test_multimodal_facies_net_forward():
    batch_size = 4
    num_classes = 4
    h, w = 256, 256

    model = fc.MultiModalFaciesNet(num_classes=num_classes)

    img = torch.randn(batch_size, 3, h, w)
    log = torch.randn(batch_size, 10)

    y = model(img, log)

    assert y.shape == (
        batch_size, num_classes), f"Expected output shape {(batch_size, num_classes)}, got {y.shape}"


def test_multimodal_output_is_finite():
    model = fc.MultiModalFaciesNet()
    img = torch.randn(2, 3, 256, 256)
    log = torch.randn(2, 10)

    y = model(img, log)

    assert torch.isfinite(y).all(), "Model output contains NaN or Inf values"
