import torch

from rockml.models.facies_classifiers import fpn_resnet as fpn

# ----------------------------
# Config
# ----------------------------
BATCH = 2
IMG_H = 224
IMG_W = 224
NUM_CLASSES = 4
LOG_DIM = 10
EMBED_DIM = 256


# ============================
# 1) FocalLoss
# ============================
def test_focal_loss_scalar_and_backward():
    loss_fn = fpn.FocalLoss(gamma=2.0)

    logits = torch.randn(BATCH, NUM_CLASSES, requires_grad=True)
    targets = torch.randint(0, NUM_CLASSES, (BATCH,), dtype=torch.long)

    loss = loss_fn(logits, targets)

    assert loss.ndim == 0, "FocalLoss output should be a scalar"
    loss.backward()
    assert logits.grad is not None, "Backward should produce gradients on logits"


# ============================
# 2) ResNetFPN backbone
# ============================
def test_resnet_fpn_returns_three_feature_maps():
    model = fpn.ResNetFPN(out_channels=EMBED_DIM)
    model.eval()

    x = torch.randn(BATCH, 3, IMG_H, IMG_W)
    with torch.no_grad():
        p2, p3, p4 = model(x)

    # batch + channels
    assert p2.shape[0] == BATCH and p2.shape[1] == EMBED_DIM
    assert p3.shape[0] == BATCH and p3.shape[1] == EMBED_DIM
    assert p4.shape[0] == BATCH and p4.shape[1] == EMBED_DIM

    # spatial sizes should decrease deeper in pyramid
    assert p2.shape[-2] > p3.shape[-2] > p4.shape[-2], "H should decrease (p2>p3>p4)"
    assert p2.shape[-1] > p3.shape[-1] > p4.shape[-1], "W should decrease (p2>p3>p4)"


# ============================
# 3) PrototypeHead
# ============================
def test_prototype_head_logits_shape():
    proto_per_class = 3
    head = fpn.PrototypeHead(
        embed_dim=EMBED_DIM, num_classes=NUM_CLASSES, proto_per_class=proto_per_class)

    z = torch.randn(BATCH, EMBED_DIM)
    logits = head(z)

    assert logits.shape == (
        BATCH, NUM_CLASSES), "PrototypeHead should output [B, C] logits"


def test_prototype_head_backward():
    proto_per_class = 3
    head = fpn.PrototypeHead(
        embed_dim=EMBED_DIM, num_classes=NUM_CLASSES, proto_per_class=proto_per_class)

    z = torch.randn(BATCH, EMBED_DIM, requires_grad=True)
    logits = head(z)
    targets = torch.randint(0, NUM_CLASSES, (BATCH,), dtype=torch.long)

    loss = torch.nn.functional.cross_entropy(logits, targets)
    loss.backward()

    assert z.grad is not None, "Gradient should flow back to input embedding z"
    assert head.prototypes.grad is not None, "Gradient should flow to prototypes parameters"


# ============================
# 4) Full model: image + log
# ============================
def test_full_model_forward_shape():
    model = fpn.ResNetFPNPrototypeWithLog(
        num_classes=NUM_CLASSES,
        embed_dim=EMBED_DIM,
        proto_per_class=3,
        log_dim=LOG_DIM,
    )
    model.eval()

    image = torch.randn(BATCH, 3, IMG_H, IMG_W)
    log_feat = torch.randn(BATCH, LOG_DIM)

    with torch.no_grad():
        logits = model(image, log_feat)

    assert logits.shape == (
        BATCH, NUM_CLASSES), "Full model should output [B, C] logits"


def test_full_model_backward_has_parameter_grads():
    model = fpn.ResNetFPNPrototypeWithLog(
        num_classes=NUM_CLASSES,
        embed_dim=EMBED_DIM,
        proto_per_class=3,
        log_dim=LOG_DIM,
    )

    image = torch.randn(BATCH, 3, IMG_H, IMG_W)
    log_feat = torch.randn(BATCH, LOG_DIM)
    targets = torch.randint(0, NUM_CLASSES, (BATCH,), dtype=torch.long)

    logits = model(image, log_feat)
    loss = torch.nn.functional.cross_entropy(logits, targets)
    loss.backward()

    # Make sure at least some parameters got gradients
    got_any_grad = False
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            got_any_grad = True
            break

    assert got_any_grad, "At least one model parameter should receive gradients"
