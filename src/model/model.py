import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import cfg
from model.fph import FPH, AddCoord
from model.restormer import TransformerBlock, get_restormer
from model.srm import SRMHighFreqBranch
from loss.focal_loss import *


def get_mlp(in_channels, out_channels=None, bias=False):
    return nn.Sequential(
        nn.Conv2d(in_channels, in_channels // 2, 1, bias=bias),
        nn.GELU(),
        nn.Conv2d(in_channels // 2, out_channels, 1, bias=bias))


class ADCDNet(nn.Module):
    def __init__(self,
                 cls_n=2,
                 loc_out_dim=96,  # number of classes
                 rec_out_dim=4,  # reconstruction output channels RGB + DCT
                 dct_feat_dim=256,
                 focal_in_dim=[192, 96, 96, 96],
                 focal_out_dim=32,
                 pp_scale_n=4,  # number of channels in the pp map
                 ):
        super().__init__()
        # rgb encoder + localization branch
        self.restormer_loc = get_restormer(model_name='full_model', out_channels=loc_out_dim)
        self.load_docres()
        # reconstruction branch
        self.restormer_rec = get_restormer(model_name='decoder_only', out_channels=rec_out_dim)
        # dct encoder
        self.dct_encoder = FPH()
        # alignment score predictor
        self.dct_align_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(dct_feat_dim, dct_feat_dim // 2, bias=False),
            nn.BatchNorm1d(dct_feat_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(dct_feat_dim // 2, 2, bias=False)
        )
        self.add_coord = AddCoord(with_r=False)

        self.focal_proj = nn.ModuleList(
            [get_mlp(in_channels=focal_in_dim[i], out_channels=focal_out_dim)
             for i in range(len(focal_in_dim))])

        # pristine prototype estimation
        self.pp_scale_proj = get_mlp(in_channels=pp_scale_n, out_channels=loc_out_dim)
        self.pp_bias_proj = get_mlp(in_channels=pp_scale_n, out_channels=loc_out_dim)
        self.out_head = get_mlp(in_channels=loc_out_dim, out_channels=cls_n)

    def forward(self, img, dct, qt, mask, ocr_mask, is_train=True):
        img_size = img.size(2)

        # get alignment score & multi-scale dct features
        as_feat, ms_dct_feats = self.dct_encoder(dct, qt)
        align_logits = self.dct_align_head(as_feat)
        align_score = F.softmax(align_logits, dim=1)[:, -1]

        # get rgb feature & localization
        feat, cnt_feats, frg_feats, pp_feats = self.restormer_loc(
            img=torch.cat([self.add_coord(img), torch.zeros_like(ocr_mask)], 1),
            ms_dct_feats=ms_dct_feats,
            dct_align_score=align_score)

        pp_maps = self.get_pp_map(pp_feats, ocr_mask, img_size)
        pp_scale = self.pp_scale_proj(pp_maps)
        pp_bias = self.pp_bias_proj(pp_maps)
        feat = feat * pp_scale + pp_bias
        logits = self.out_head(feat)

        rec_items, focal_losses = None, None
        if is_train:
            shuffle_rec_img = self.restormer_rec(cnt_feats, frg_feats, is_shuffle=True)
            norm_dct = (dct.float() / 20.0)
            rec_items = (shuffle_rec_img, norm_dct)

            # focal
            focal_losses = tuple([supcon_parallel(self.focal_proj[i](pp_feats[i]), mask) for i in range(len(pp_feats))])

        return logits, pp_feats, align_logits, rec_items, focal_losses

    def get_pp_map(self, pp_feats, y, img_size):
        maps_per_level = []

        # pre-compute background mask once; it gets resized inside the loop
        y = y.float()

        for f in pp_feats:  # -- loop only over pyramid levels
            f = F.normalize(f, p=2, dim=1)  # [B, C, H, W], channel-wise ℓ₂-norm
            _, c, h, w = f.shape

            # resize mask to feature resolution and create 0/1 background mask
            bg_mask = (F.interpolate(y, size=(h, w), mode="nearest") == 0).float()  # [B, 1, H, W]

            # -------- background mean feature (vectorised over batch) ----------
            bg_sum = (f * bg_mask).sum(dim=(2, 3))  # [B, C]
            bg_count = bg_mask.sum(dim=(2, 3)).clamp_min(1.0)  # avoid ÷0
            bg_mean = F.normalize(bg_sum / bg_count, p=2, dim=1)  # [B, C]

            # -------- cosine-similarity map (dot product: both vectors are normed) ----------
            sim = (f * bg_mean[:, :, None, None]).sum(dim=1, keepdim=True)  # [B, 1, H, W]

            # upscale to final resolution
            sim = F.interpolate(sim, size=(img_size, img_size),
                                mode="bilinear", align_corners=False)  # [B, 1, S, S]

            maps_per_level.append(sim)  # (keep extra channel)

        # L maps stacked along channel dim → [B, L, S, S]
        return torch.cat(maps_per_level, dim=1)

    def load_docres(self):
        ckpt = torch.load(cfg.docres_ckpt_path, map_location='cpu', weights_only=True)['model_state']
        # remove 'output' layer in ckpt
        for name in list(ckpt.keys()):
            if 'output' in name:
                ckpt.pop(name)
        miss, unexpected = self.restormer_loc.load_state_dict(self.rm_ckpt_module(ckpt), strict=False)
        print('Missed keys:', miss)
        print('Unexpected keys:', unexpected)

    def rm_ckpt_module(self, cp_dict):
        new_cp_dict = {}
        for key in cp_dict:
            if key.startswith('module.'):
                new_cp_dict[key[7:]] = cp_dict[key]
            else:
                new_cp_dict[key] = cp_dict[key]
        return new_cp_dict


def enable_grad_checkpointing(model: nn.Module):
    """Wrap Restormer TransformerBlocks with activation checkpointing to save VRAM."""
    for mod in model.modules():
        if isinstance(mod, TransformerBlock) and not getattr(mod, "_ckpt_wrapped", False):
            orig_forward = mod.forward

            def _ckpt_forward(x, _orig=orig_forward):
                if torch.is_grad_enabled() and x.requires_grad:
                    return checkpoint(_orig, x, use_reentrant=False)
                return _orig(x)

            mod.forward = _ckpt_forward
            mod._ckpt_wrapped = True


class ADCDNetWithBGSRM(ADCDNet):
    """ADCD-Net augmented with zero-init BG-SRM (or Vanilla SRM ablation) before out_head."""

    def __init__(
        self,
        srm_mode: str = "bgsrm",
        trunc_threshold: float = 3.0,
        local_win: int = 9,
        srm_hidden: int = 16,
        sat_guard: bool = False,
        sat_low: float = 1.0,
        sat_high: float = 254.5,
        **kwargs,
    ):
        super().__init__(**kwargs)
        loc_out_dim = kwargs.get("loc_out_dim", 96)
        self.srm_mode = srm_mode
        self.sat_guard = bool(sat_guard)
        self.srm_branch = SRMHighFreqBranch(
            mode=srm_mode,
            out_channels=loc_out_dim,
            trunc_threshold=trunc_threshold,
            local_win=local_win,
            hidden_channels=srm_hidden,
            sat_guard=sat_guard,
            sat_low=sat_low,
            sat_high=sat_high,
        )

    def forward(self, img, dct, qt, mask, ocr_mask, is_train=True):
        img_size = img.size(2)

        as_feat, ms_dct_feats = self.dct_encoder(dct, qt)
        align_logits = self.dct_align_head(as_feat)
        align_score = F.softmax(align_logits, dim=1)[:, -1]

        feat, cnt_feats, frg_feats, pp_feats = self.restormer_loc(
            img=torch.cat([self.add_coord(img), torch.zeros_like(ocr_mask)], 1),
            ms_dct_feats=ms_dct_feats,
            dct_align_score=align_score,
        )

        pp_maps = self.get_pp_map(pp_feats, ocr_mask, img_size)
        pp_scale = self.pp_scale_proj(pp_maps)
        pp_bias = self.pp_bias_proj(pp_maps)
        feat = feat * pp_scale + pp_bias
        feat = self.srm_branch(img, feat, ocr_mask=ocr_mask)
        logits = self.out_head(feat)

        rec_items, focal_losses = None, None
        if is_train:
            shuffle_rec_img = self.restormer_rec(cnt_feats, frg_feats, is_shuffle=True)
            norm_dct = (dct.float() / 20.0)
            rec_items = (shuffle_rec_img, norm_dct)
            focal_losses = tuple(
                [supcon_parallel(self.focal_proj[i](pp_feats[i]), mask) for i in range(len(pp_feats))]
            )

        return logits, pp_feats, align_logits, rec_items, focal_losses

    def load_pretrained_adcdnet(self, ckpt_path: str):
        """Load pretrained ADCDNet weights strictly for the backbone while leaving srm_branch intact."""
        ckpt_obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        state_dict = ckpt_obj.get("model", ckpt_obj.get("state_dict", ckpt_obj))
        clean_sd = self.rm_ckpt_module(state_dict)
        missing, unexpected = self.load_state_dict(clean_sd, strict=False)
        assert len(unexpected) == 0, f"Unexpected keys when loading {ckpt_path}: {unexpected}"
        non_srm_missing = [k for k in missing if not k.startswith("srm_branch.")]
        assert len(non_srm_missing) == 0, f"Missing non-SRM keys when loading {ckpt_path}: {non_srm_missing}"
        return missing, unexpected

    @torch.no_grad()
    def extract_forensic_maps(self, img, dct, qt, ocr_mask):
        """Return logits, low-freq PPE maps, and high-freq BG-SRM maps for 300 DPI visualization."""
        img_size = img.size(2)
        as_feat, ms_dct_feats = self.dct_encoder(dct, qt)
        align_logits = self.dct_align_head(as_feat)
        align_score = F.softmax(align_logits, dim=1)[:, -1]

        feat, _, _, pp_feats = self.restormer_loc(
            img=torch.cat([self.add_coord(img), torch.zeros_like(ocr_mask)], 1),
            ms_dct_feats=ms_dct_feats,
            dct_align_score=align_score,
        )

        pp_maps = self.get_pp_map(pp_feats, ocr_mask, img_size)
        feat = feat * self.pp_scale_proj(pp_maps) + self.pp_bias_proj(pp_maps)
        feat, srm_maps = self.srm_branch(img, feat, ocr_mask=ocr_mask, return_maps=True)
        logits = self.out_head(feat)

        return {
            "logits": logits,
            "pp_maps": pp_maps,
            **srm_maps,
        }
