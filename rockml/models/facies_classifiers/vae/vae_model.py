import torch
import torch.nn as nn
import torch.nn.functional as F


def reparameterize(mu, logvar):
    """
    Reparameterization trick to sample from N(mu, var) from N(0,1).
    """
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


def poe_fusion(mus, logvars, eps=1e-8):  ### TO FUSE BETWEEN MODALITY, IMPELMENATATION IS ASSISTED BY GEN-AI ###
    """
    Product of Experts fusion of Gaussian distributions.
    Args:
      mus: list of (B, Z) tensors - means from different experts
      logvars: list of (B, Z) tensors - log-variances from different experts
    Returns:
      mu_fused: (B, Z) tensor - fused mean
      logvar_fused: (B, Z) tensor - fused log-variance
    """
    # precision = 1 / var
    vars_ = [torch.exp(lv) + eps for lv in logvars]
    precisions = [1.0 / v for v in vars_]

    precision_sum = torch.stack(precisions, dim=0).sum(dim=0)  # (B, Z)
    mu_fused = torch.stack([m * p for m, p in zip(mus, precisions)], dim=0).sum(dim=0) / precision_sum
    var_fused = 1.0 / precision_sum
    logvar_fused = torch.log(var_fused + eps)
    return mu_fused, logvar_fused


# simple convolution block


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, p=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p), nn.BatchNorm2d(out_ch), nn.GELU(), nn.MaxPool2d(2)
        )

    def forward(self, x):
        return self.block(x)


# for image data


class ImgEncoder(nn.Module):
    """
    Returns mu, logvar for image.
    Uses adaptive pooling to collapse all features into a fixed-size representation.
    """

    def __init__(self, in_ch=1, latent_size=32, base=32):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(in_ch, base),
            ConvBlock(base, base * 2),
            ConvBlock(base * 2, base * 4),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc = nn.Linear(base * 4 * 4 * 4, 256)
        self.mu = nn.Linear(256, latent_size)
        self.logvar = nn.Linear(256, latent_size)

    def forward(self, x_img):
        h = self.features(x_img)
        h = self.pool(h)
        h = torch.flatten(h, 1)
        h = F.gelu(self.fc(h))
        return self.mu(h), self.logvar(h)


class ImgDecoder(nn.Module):
    """
    Decodes latent -> image (B, C, H, W).
    You must set out_hw to your training image size.
    """

    def __init__(self, out_ch=1, latent_size=32, base=32, out_hw=(64, 64)):
        super().__init__()
        self.out_hw = out_hw
        self.fc = nn.Sequential(
            nn.Linear(latent_size, 256),
            nn.GELU(),
            nn.Linear(256, base * 4 * 4 * 4),
            nn.GELU(),
        )
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base * 4, base * 2, 3, padding=1),
            nn.BatchNorm2d(base * 2),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base * 2, base, 3, padding=1),
            nn.BatchNorm2d(base),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base, out_ch, 3, padding=1),
        )

    def forward(self, z):
        h = self.fc(z).view(z.size(0), -1, 4, 4)  # (B, base*4, 4, 4)
        x = self.up(h)
        x = torch.sigmoid(x)
        # ensure exact size if needed, in here by interpolating
        if x.shape[-2:] != self.out_hw:
            x = F.interpolate(x, size=self.out_hw, mode="bilinear", align_corners=False)
        return x


### for tabular data


class TabEncoder(nn.Module):
    def __init__(self, in_dim, latent_size=32, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.mu = nn.Linear(hidden, latent_size)
        self.logvar = nn.Linear(hidden, latent_size)

    def forward(self, x_tab):
        h = self.net(x_tab)
        return self.mu(h), self.logvar(h)


class TabDecoder(nn.Module):
    def __init__(self, out_dim, latent_size=32, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_size, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, z):
        # For continuous tabular features: return raw values (use MSE)
        return self.net(z)


class MultiModalELBO(nn.Module):
    """
    Computes ELBO loss for MultiModalVAE.
    recon_img and x_img can be None (if no image modality)
    recon_tab and x_tab can be None (if no tabular modality)
    can calculate the loss using bce or mse for image recon
    """

    def __init__(self, beta: float = 1.0, img_recon="bce"):
        super().__init__()
        self.beta = beta
        assert img_recon in ["bce", "mse"]
        self.img_recon = img_recon

    def forward(self, recon_img, x_img, recon_tab, x_tab, mu, logvar):
        loss_recon = 0.0

        # Image recon
        if (recon_img is not None) and (x_img is not None):
            if self.img_recon == "bce":
                # sum over everything (matches your style)
                loss_recon = loss_recon + F.binary_cross_entropy(recon_img, x_img, reduction="sum")
            else:
                loss_recon = loss_recon + F.mse_loss(recon_img, x_img, reduction="sum")

        # Tabular recon
        if (recon_tab is not None) and (x_tab is not None):
            loss_recon = loss_recon + F.mse_loss(recon_tab, x_tab, reduction="sum")

        # KL Divergence calculatoni
        kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return loss_recon + self.beta * kld


class MultiModalVAE(nn.Module):
    """
    Supports image + tabular.
    """

    def __init__(self, img_in_ch, tab_in_dim, latent_size=32, img_hw=(64, 64)):
        super().__init__()
        self.latent_size = latent_size
        self.img_enc = ImgEncoder(in_ch=img_in_ch, latent_size=latent_size)
        self.tab_enc = TabEncoder(in_dim=tab_in_dim, latent_size=latent_size)

        self.img_dec = ImgDecoder(out_ch=img_in_ch, latent_size=latent_size, out_hw=img_hw)
        self.tab_dec = TabDecoder(out_dim=tab_in_dim, latent_size=latent_size)

    def encode(self, x_img=None, x_tab=None):
        mus, logvars = [], []

        # check te input data
        if x_img is not None:
            mu_i, lv_i = self.img_enc(x_img)
            mus.append(mu_i)
            logvars.append(lv_i)

        if x_tab is not None:
            mu_t, lv_t = self.tab_enc(x_tab)
            mus.append(mu_t)
            logvars.append(lv_t)

        if len(mus) == 0:
            raise ValueError("At least one modality must be provided (x_img or x_tab).")

        if len(mus) == 1:
            return mus[0], logvars[0]

        # Fuse both modalities
        return poe_fusion(mus, logvars)

    def forward(self, x_img=None, x_tab=None):
        mu, logvar = self.encode(x_img, x_tab)
        z = reparameterize(mu, logvar)

        recon_img = self.img_dec(z) if x_img is not None else None
        recon_tab = self.tab_dec(z) if x_tab is not None else None
        return recon_img, recon_tab, mu, logvar

    @torch.no_grad()
    def extract_latent(self, x_img=None, x_tab=None, use_mu=True):
        self.eval()
        mu, logvar = self.encode(x_img, x_tab)
        if use_mu:
            return mu
        return reparameterize(mu, logvar)
