import torch
from rockml.models.facies_classifiers.vae.vae_model import ImgEncoder, ImgDecoder, TabEncoder, TabDecoder, MultiModalVAE


def test_img_encoder_decoder_shapes():
    B, C, H, W = 2, 1, 64, 64
    Z = 16
    x = torch.randn(B, C, H, W)

    enc = ImgEncoder(in_ch=C, latent_size=Z, base=16)
    mu, lv = enc(x)
    assert mu.shape == (B, Z)
    assert lv.shape == (B, Z)

    dec = ImgDecoder(out_ch=C, latent_size=Z, base=16, out_hw=(H, W))
    z = torch.randn(B, Z)
    recon = dec(z)
    assert recon.shape == (B, C, H, W)
    assert recon.min().item() >= 0.0 and recon.max().item() <= 1.0, "Decoder output should be sigmoid-bounded"


def test_tab_encoder_decoder_shapes():
    B, D, Z = 2, 10, 16
    x = torch.randn(B, D)

    enc = TabEncoder(in_dim=D, latent_size=Z, hidden=32)
    mu, lv = enc(x)
    assert mu.shape == (B, Z)
    assert lv.shape == (B, Z)

    dec = TabDecoder(out_dim=D, latent_size=Z, hidden=32)
    z = torch.randn(B, Z)
    recon = dec(z)
    assert recon.shape == (B, D)


def test_multimodalvae_forward_both_modalities():
    B, C, H, W = 2, 1, 64, 64
    D, Z = 10, 16
    model = MultiModalVAE(img_in_ch=C, tab_in_dim=D, latent_size=Z, img_hw=(H, W))

    x_img = torch.randn(B, C, H, W)
    x_tab = torch.randn(B, D)
    recon_img, recon_tab, mu, lv = model(x_img=x_img, x_tab=x_tab)

    assert recon_img is not None and recon_img.shape == (B, C, H, W)
    assert recon_tab is not None and recon_tab.shape == (B, D)
    assert mu.shape == (B, Z)
    assert lv.shape == (B, Z)
