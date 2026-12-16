"""
model.py

Model multi-task ringan:
    encoder (timm, fallback torchvision) -> feature multi-skala
    UNet decoder -> depth map [1,H,W]
    global head  -> bbox [4], objectness [1], keypoints [4x3], light [3 logits]

Keypoint punya DUA jalur (bisa dipilih saat forward):
    - "regress": langsung regresi (x,y) dari fitur  (default)
    - "geometry": hitung (x,y) memakai height kamera + depth (Pythagoras-style)
        -> diaktifkan bertahap saat training (lihat train.py). Di sini disediakan
        fungsi bantu; penggabungannya dikontrol lewat argumen forward.

Ganti encoder cukup dengan mengganti string `encoder_name`.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------
# encoder builder: timm utama, torchvision fallback
# ------------------------------------------------------------
def build_encoder(encoder_name, pretrained=True, in_chans=3):
    """Return (encoder_module, list_of_feature_channels).
    encoder mengeluarkan list feature multi-skala (5 level, stride 2..32)."""
    try:
        import timm
        enc = timm.create_model(encoder_name, features_only=True,
                                pretrained=pretrained, in_chans=in_chans)
        chs = enc.feature_info.channels()
        return enc, chs, "timm"
    
    except ImportError:
        pass
    
    except Exception as e:
        raise RuntimeError(
            f"timm gagal membuat '{encoder_name}': {e}\n"
            f"Pastikan nama encoder valid untuk timm, atau install timm: pip install timm"
        )
        
    # ---- fallback torchvision (terbatas) ----
    try:
        import torchvision
        from torchvision.models.feature_extraction import create_feature_extractor
    except ImportError:
        raise ImportError("timm or torchvision is required, pip install timm")
        
    raise NotImplementedError(
        "Fallback torchvision belum dipetakan untuk encoder ini. "
        "Paling mudah: install timm (pip install timm) lalu pakai nama timm, "
        "mis. 'efficientnet_b0', 'mobilenetv3_small_100', 'mobilenetv2_100'."
    )


# ------------------------------------------------------------
# UNet decoder block
# ------------------------------------------------------------
class UpBlock(nn.Module):
    
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.reduce = nn.Conv2d(in_ch, out_ch, 1)
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups=4, num_channels=out_ch), 
            nn.LeakyReLU(inplace=True),
            
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups=4, num_channels=out_ch), 
            nn.LeakyReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = self.reduce(x)
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        
        return self.conv(x)


class LightweightUpBlock(nn.Module):
    """Add projected skip features and refine with depthwise separable convolution."""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.low = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.skip = nn.Conv2d(skip_ch, out_ch, 1, bias=False)
        self.refine = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, groups=out_ch, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
        )

    def forward(self, x, skip):
        low = F.interpolate(self.low(x), size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.refine(low + self.skip(skip))


# ------------------------------------------------------------
# main model
# ------------------------------------------------------------
class MultiTaskNet(nn.Module):
    DENSE_PREFIXES = ("up1.", "up2.", "up3.", "up4.", "depth_head.")

    def __init__(self, encoder_name="efficientnet_b0", pretrained=True,
                    n_light=3, n_keypoints=4, max_objects=4, decoder_ch=(256, 128, 64, 32), 
                    min_depth=1e-3, max_depth=20.0, predict_height=True, predict_bbox=True,
                    depth_decoder="standard", direct_angle=False, midpoint_output=False, keypoint_grid=False,
                    entrance_regression=False, entrance_aux_dense=False,
                    ):
        super().__init__()
        if depth_decoder not in ("standard", "lightweight"):
            raise ValueError(f"Unknown depth decoder: {depth_decoder}")
        if entrance_regression and (midpoint_output or n_keypoints != 4):
            raise ValueError("Entrance regression requires four named keypoints")
        if entrance_aux_dense and not entrance_regression:
            raise ValueError("Training-only dense supervision requires entrance regression")
        self.encoder, enc_chs, self.enc_src = build_encoder(encoder_name, pretrained)
        self.enc_chs = enc_chs
        self.n_keypoints = n_keypoints
        self.max_objects = max_objects
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.entrance_regression = entrance_regression
        self.entrance_aux_dense = entrance_aux_dense

        c5, c4, c3, c2, c1 = enc_chs[-1], enc_chs[-2], enc_chs[-3], enc_chs[-4], enc_chs[-5]
        d1, d2, d3, d4 = decoder_ch
        
        stages = ((c5, c4, d1), (d1, c3, d2), (d2, c2, d3), (d3, c1, d4))
        for stage, channels in enumerate(stages, start=1):
            setattr(self, f"up{stage}", UpBlock(*channels))
        self.depth_head = nn.Conv2d(d4, 1, 1)

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head_feat = nn.Sequential(
                            nn.Linear(c5, 256), 
                            nn.LeakyReLU(inplace=True)
                        )
        M, K = max_objects, n_keypoints
        self.bbox_head   = nn.Linear(256, M * 4)        # cx,cy,w,h per slot
        self.obj_head    = nn.Linear(256, M)            # objectness per slot
        self.kpt_head    = nn.Linear(256, M * K * 2)    # x,y per keypoint per slot
        self.light_head  = nn.Linear(256, n_light)      # per gambar
        self.height_head = nn.Linear(256, 1)            # log(height_cm)
        # Keep the initialization order of the retained heads identical to V3.
        if not predict_height:
            del self.height_head
        if not predict_bbox:
            del self.bbox_head
        if depth_decoder == "lightweight" and (not entrance_regression or entrance_aux_dense):
            # Draw the common initial weights exactly as in the archived control.
            with torch.random.fork_rng(devices=[]):
                for stage, channels in enumerate(stages, start=1):
                    setattr(self, f"up{stage}", LightweightUpBlock(*channels))
        if midpoint_output:
            if keypoint_grid:
                raise ValueError("The spatial correction requires a four-point output")
            del self.kpt_head
            self.midpoint_head = nn.Linear(256, M * 4)
            self.angle_head = nn.Linear(256, M * 2)
            if not direct_angle:
                del self.angle_head
        elif direct_angle:
            # Seed-matched V2 and V3 retain the same initialization and RNG state.
            with torch.random.fork_rng(devices=[]):
                self.angle_head = nn.Linear(256, M * 2)
        if keypoint_grid:
            with torch.random.fork_rng(devices=[]):
                self.spatial_kpt = nn.Sequential(
                    nn.AdaptiveAvgPool2d((8, 4)),
                    nn.Conv2d(c5, 16, kernel_size=1, bias=False),
                    nn.Flatten(),
                    nn.Linear(16 * 8 * 4, M * K * 2, bias=False),
                )
            nn.init.zeros_(self.spatial_kpt[-1].weight)
        if entrance_regression:
            if not entrance_aux_dense:
                del self.up1, self.up2, self.up3, self.up4, self.depth_head
            with torch.random.fork_rng(devices=[]):
                self.entrance_head = nn.Sequential(nn.Linear(c3 + c5 + 2, 64), nn.LeakyReLU(), nn.Linear(64, 1))

    def inference_state_dict(self):
        values = self.state_dict()
        return {k: v for k, v in values.items() if not k.startswith(self.DENSE_PREFIXES)} if self.entrance_aux_dense else values

    def inference_parameter_count(self):
        return sum(p.numel() for name, p in self.named_parameters()
                   if not self.entrance_aux_dense or not name.startswith(self.DENSE_PREFIXES))

    def decode_depth(self, features, size):
        f1, f2, f3, f4, f5 = features
        d = self.up1(f5, f4)
        d = self.up2(d, f3)
        d = self.up3(d, f2)
        d = self.up4(d, f1)
        depth = F.interpolate(self.depth_head(d), size=size, mode="bilinear", align_corners=False)
        return F.softplus(depth).clamp(min=self.min_depth, max=self.max_depth)

    def forward_light(self, x):
        """Run the shared encoder and signal head for signal-only supervision."""
        f5 = self.encoder(x)[-1]
        return self.light_head(self.head_feat(self.gap(f5).flatten(1)))

    def forward(self, x, height_cm=None, use_geometry=False, *, entrance_truth=None, entrance_fraction=1.0,
                return_aux_depth=False):
        H, W = x.shape[-2:]
        feats = self.encoder(x)                # list 5 feature multi-skala
        f1, f2, f3, f4, f5 = feats[-5], feats[-4], feats[-3], feats[-2], feats[-1]

        # ----- depth decoder -----
        out = {}
        if not self.entrance_regression:
            out["depth"] = self.decode_depth((f1, f2, f3, f4, f5), (H, W))
        elif self.training and self.entrance_aux_dense and return_aux_depth:
            out["aux_depth"] = self.decode_depth((f1, f2, f3, f4, f5), (H, W))

        # ----- global head -----
        global_features = self.gap(f5).flatten(1)
        g = self.head_feat(global_features)
        B = x.shape[0]
        M, K = self.max_objects, self.n_keypoints

        obj         = self.obj_head(g).view(B, M)                       # [B,M] logit
        light       = self.light_head(g)                                # [B,n_light]

        out.update(objectness=obj, light=light)
        if hasattr(self, "kpt_head"):
            logits = self.kpt_head(g)
            if hasattr(self, "spatial_kpt"):
                logits = logits + self.spatial_kpt(f5)
            out["keypoints_reg"] = torch.sigmoid(logits).view(B, M, K, 2)
        else:
            out["midpoints_reg"] = self.midpoint_head(g).sigmoid().view(B, M, 2, 2)
        if hasattr(self, "bbox_head"):
            out["bbox"] = torch.sigmoid(self.bbox_head(g)).view(B, M, 4)
        if hasattr(self, "height_head"):
            out["log_height"] = self.height_head(g)
        if hasattr(self, "angle_head"):
            out["angle_vector"] = self.angle_head(g).view(B, M, 2)
        if self.entrance_regression:
            centers = out["keypoints_reg"][..., 2:, :].mean(dim=-2).detach()
            if entrance_truth is not None:
                valid = torch.isfinite(entrance_truth).all(dim=-1, keepdim=True)
                valid &= ((entrance_truth >= 0) & (entrance_truth < 1)).all(dim=-1, keepdim=True)
                truth = torch.where(valid, entrance_truth, centers)
                offset_px = (centers - truth) * centers.new_tensor((W, H))
                close = offset_px.norm(dim=-1, keepdim=True) <= 8.0
                centers = torch.where(close, truth.lerp(centers, entrance_fraction), truth)
            grid = (centers * 2.0 - 1.0).unsqueeze(2)
            local = F.grid_sample(f3, grid, padding_mode="border", align_corners=False).squeeze(-1).transpose(1, 2)
            features = torch.cat((local, global_features.unsqueeze(1).expand(-1, M, -1), centers), dim=-1)
            distance = self.entrance_head(features).squeeze(-1)
            out["entrance_distance"] = F.softplus(distance).clamp(min=self.min_depth, max=self.max_depth)

        # for pred_key in out.keys(): 
        #     print(f"{pred_key} : {out[pred_key].min()} {out[pred_key].max()} {out[pred_key].mean()}")

        # ----- jalur geometry (opsional) -----
        # saat deployment height tak diketahui -> pakai height prediksi model
        if use_geometry:
            if self.entrance_regression:
                raise ValueError("Depth-and-height geometry requires dense depth")
            if "keypoints_reg" not in out:
                raise ValueError("Depth-and-height geometry requires four keypoints")
            if height_cm is None and "log_height" not in out:
                raise ValueError("Geometry mode requires an explicit camera height")
            h_use = height_cm if height_cm is not None else torch.exp(out["log_height"])
            out["keypoints_geo"] = self._geometry_keypoints(out["keypoints_reg"], out["depth"], h_use)

        return out

    @staticmethod
    def _geometry_keypoints(kpt_reg, depth, height_cm):
        """
        Estimasi jarak horizontal tiap keypoint via Pythagoras:
            horizontal = sqrt(max(depth^2 - height^2, 0))
        kpt_reg : [B,M,K,2] (x,y normalized)
        depth   : [B,1,H,W] meter
        height  : [B,1] cm
        Return  : [B,M,K,3] -> (x, y, horizontal_dist_meter)
        """
        B, M, K, _ = kpt_reg.shape
        h_m = (height_cm.view(B, 1, 1) / 100.0)               # [B,1,1] meter

        grid = kpt_reg.clone() * 2.0 - 1.0                    # 0..1 -> -1..1
        grid = grid.view(B, M * K, 1, 2)                      # [B,M*K,1,2]
        d_at = F.grid_sample(depth, grid, mode="bilinear", align_corners=False)             # [B,1,M*K,1]
        d_at = d_at.view(B, M, K)                             # [B,M,K] depth di kpt
        horiz = torch.sqrt(torch.clamp(d_at**2 - h_m**2, min=0.0))  # [B,M,K]
        return torch.cat([kpt_reg, horiz.unsqueeze(-1)], dim=-1)    # [B,M,K,3]
    
    
if __name__ == '__main__': 
    model = MultiTaskNet(
        encoder_name="efficientnet_b4", 
        pretrained=True,
        n_light=3, 
        n_keypoints=4, 
        max_objects=4, 
        decoder_ch=(256, 128, 64, 32)
    )
    
    sample = torch.randn(1, 3, 256, 128)
    pred = model(sample)
    
    for pred_key in pred.keys():
        print(f"{pred_key} : {pred[pred_key].shape}")
