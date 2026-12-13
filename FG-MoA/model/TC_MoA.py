# Adapted from TC-MoA: https://github.com/YangSun22/TC-MoA
import torch
import torch.nn as nn
import math

from model.MMOE import MMoE


class ConvFusionLayer(nn.Module):
    """Spatial mixing applied to the fused feature map."""

    def __init__(
        self,
        dim=1024,
        r = 32,

    ):
        super().__init__()
        self.dim = dim
        kersize =3
        self.conv1 = nn.Conv2d(dim,dim//4,(1, 1),bias=False,padding=0)
        self.conv2 = nn.Conv2d(dim//4,dim//4,(kersize, kersize),bias=False,padding=1)
        self.conv3 = nn.Conv2d(dim//4,dim,(1, 1),bias=False,padding=0)

    def forward(self, x,H,W):

        feature = x
        B,L,N = feature.shape
        feature = feature.permute(0,2,1).view(B,N,H,W)
        feature = self.conv1(feature)
        feature = self.conv2(feature)
        feature = self.conv3(feature)
        x = feature.view(B,N,H*W).permute(0,2,1)
        return x


class BiMixtureOfAdapters(nn.Module):
    """Route paired features and modulate the two source prompts after aggregation."""

    def __init__(
        self,
        dim=1024,
        r=16,
        task_num=3,
        config=None,
    ):
        super().__init__()
        self.dim = dim
        self.dimReduction = nn.Linear(dim*2, dim//4, bias=False)
        self.MoA = MMoE(dim//4, dim//4, 4,dim//32, noisy_gating=True, k=2,task_num=3)

        self.modal_shifts = nn.ParameterList([
            nn.Parameter(torch.zeros(dim)) for i in range(2*task_num)
        ])
        self.MoA_sigmoid = nn.Sigmoid()
        self.norm1 = nn.LayerNorm(dim*2)
        self.norm2 = nn.LayerNorm(dim//4)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.init_scale_shift()

    def init_scale_shift(self):
        for layer in self.modal_shifts:
            nn.init.normal_(layer, std=.02)
        torch.nn.init.xavier_uniform_(self.dimReduction.weight)

    def forward(self, x,t,x_raw,t_raw,task_index):
        y = torch.cat([x,t],dim=-1)   #B N C
        B,N,C = x.shape
        y = self.norm1(y)
        y = self.dimReduction(y)
        y = self.norm2(y)
        y = y.view(B*N,C//4)
        y, aux_loss = self.MoA(y, task_index)
        y = y.view(B,N,C//4)
        prompt_x,prompt_t= torch.chunk(y,2,dim=-1)
        prompt_x, prompt_t = apply_frequency_guided_prompt(
            prompt_x, prompt_t,
            img_x=x_raw,
            img_y=t_raw,
            gamma=0.8
        )

        prompt_x = self.gap(prompt_x)
        prompt_x = self.MoA_sigmoid(prompt_x)
        prompt_t = self.gap(prompt_t)
        prompt_t = self.MoA_sigmoid(prompt_t)


        out_x= prompt_x  * x
        out_t= prompt_t  * t
        out_x = torch.add(out_x, self.modal_shifts[task_index*2+0], alpha=1)
        out_t = torch.add(out_t, self.modal_shifts[task_index*2+1], alpha=1)
        return out_x,out_t,prompt_x,prompt_t,aux_loss


def frequency_energy_map(img, high_freq_ratio=0.2):
    """
    img: [B, C, H, W] tensor, one modality input (e.g. visible or infrared)
    high_freq_ratio: the ratio of high-frequency region to keep (outer ring)
    return: [B] frequency energy scalar per image
    """
    _, _, H, W = img.shape
    fft = torch.fft.fft2(img, norm='ortho')  # [B, C, H, W], complex64
    fft_shift = torch.fft.fftshift(fft, dim=(-2, -1))  # Keep image and window order intact.

    # Compute magnitude
    magnitude = torch.abs(fft_shift)  # [B, C, H, W]

    # Create high frequency mask (outer ring)
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    radius = ((yy - H/2)**2 + (xx - W/2)**2).sqrt().to(img.device)
    max_radius = radius.max()
    mask = (radius >= max_radius * (1 - high_freq_ratio)).float()  # [H, W]

    # Broadcast and apply mask
    mask = mask[None, None, :, :]  # [1,1,H,W]
    high_freq_mag = magnitude * mask

    # Sum high frequency energy per image
    energy = high_freq_mag.sum(dim=[1, 2, 3])  # [B]
    return energy


def apply_frequency_guided_prompt(prompt_x, prompt_y, img_x, img_y, gamma=0.8, eps=1e-8):
    """
    prompt_x, prompt_y: [batch, tokens, channels] after expert aggregation
    img_x, img_y: [B, C, H, W] raw input images
    return: updated prompts with frequency prior
    """

    # Step 1: Compute frequency energies
    energy_x = frequency_energy_map(img_x)  # [B]
    energy_y = frequency_energy_map(img_y)  # [B]
    total = energy_x + energy_y + eps
    w_x = (energy_x / total).view(-1, 1, 1, 1)  # [B,1,1,1]
    w_y = (energy_y / total).view(-1, 1, 1, 1)

    if prompt_x.shape[0] != img_x.shape[0]:
        raise ValueError(
            f"The batch size of the prompts {prompt_x.shape[0]} and the images {img_x.shape[0]} must match.")

    # Interpolate with the source energy ratio on the square token grid.
    B,L,C = prompt_x.shape

    side = int(math.sqrt(L))
    if side * side != L:
        return prompt_x, prompt_y
    prompt_x_reshaped = prompt_x.view(B, side, side, C)
    prompt_y_reshaped = prompt_y.view(B, side, side, C)
    prompt_x_mod = gamma * prompt_x_reshaped + (1 - gamma) * w_x
    prompt_y_mod = gamma * prompt_y_reshaped + (1 - gamma) * w_y

    prompt_x_mod = prompt_x_mod.view(B, L, C)
    prompt_y_mod = prompt_y_mod.view(B, L, C)

    return prompt_x_mod, prompt_y_mod
