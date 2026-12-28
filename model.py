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
from training_methods import TaskBalance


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


# ------------------------------------------------------------
# main model
# ------------------------------------------------------------
class MultiTaskNet(nn.Module):
    def __init__(self, encoder_name="efficientnet_b0", pretrained=True,
                    n_light=3, n_keypoints=4, max_objects=4, decoder_ch=(256, 128, 64, 32), 
                    min_depth=1e-3, max_depth=20.0, predict_height=True, predict_bbox=True,
                    signal_multiscale=False, full_resolution_depth=False,
                    signal_hierarchical=False, signal_fpn=False, signal_attention=False,
                    signal_separate_projection=False, signal_embedding=False,
                    task_balancing=None
                    ):
        super().__init__()
        self.encoder, enc_chs, self.enc_src = build_encoder(encoder_name, pretrained)
        self.enc_chs = enc_chs
        self.n_keypoints = n_keypoints
        self.max_objects = max_objects
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.signal_multiscale = signal_multiscale
        self.full_resolution_depth = full_resolution_depth
        if sum((signal_hierarchical, signal_fpn, signal_attention, signal_multiscale)) > 1:
            raise ValueError("Choose one signal head")
        self.signal_hierarchical = signal_hierarchical
        self.signal_fpn = signal_fpn
        self.signal_attention = signal_attention
        self.signal_separate_projection = signal_separate_projection
        self.signal_embedding = signal_embedding
        if task_balancing:
            self.task_balance = TaskBalance(task_balancing)

        c5, c4, c3, c2, c1 = enc_chs[-1], enc_chs[-2], enc_chs[-3], enc_chs[-4], enc_chs[-5]
        d1, d2, d3, d4 = decoder_ch
        
        self.up1 = UpBlock(c5, c4, d1)
        self.up2 = UpBlock(d1, c3, d2)
        self.up3 = UpBlock(d2, c2, d3)
        self.up4 = UpBlock(d3, c1, d4)
        if full_resolution_depth:
            self.up5 = UpBlock(d4, 3, 16)
        self.depth_head = nn.Conv2d(16 if full_resolution_depth else d4, 1, 1)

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
        if signal_multiscale:
            self.signal_fuse = nn.Sequential(
                nn.Linear(c3 + c4 + c5, 256), nn.LeakyReLU(inplace=True))
            self.light_head = nn.Linear(256, n_light)
        self.height_head = nn.Linear(256, 1)            # log(height_cm)
        if signal_separate_projection:
            self.signal_projection = nn.Sequential(nn.Linear(c5, 256),
                                                   nn.LeakyReLU(inplace=True))
        if signal_hierarchical:
            # No-Light=0, Green=1, Red=2. Presence means recognizable color,
            # not physical absence of a traffic light.
            del self.light_head
            self.signal_presence = nn.Linear(256, 1)
            self.signal_color = nn.Linear(256, 2)
        if signal_fpn:
            del self.light_head
            self.signal_lateral3 = nn.Conv2d(c3, 64, 1)
            self.signal_lateral4 = nn.Conv2d(c4, 64, 1)
            self.signal_lateral5 = nn.Conv2d(c5, 64, 1)
            self.signal_fpn_smooth = nn.Conv2d(64, 64, 3, padding=1)
            self.signal_fpn_head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 4 * 2, 256),
                                                 nn.LeakyReLU(inplace=True), nn.Linear(256, n_light))
        if signal_attention:
            del self.light_head
            self.signal_project = nn.Conv2d(c3, 64, 1)
            self.signal_score = nn.Conv2d(64, 1, 1)
            self.signal_attention_head = nn.Sequential(nn.Linear(64, 256),
                                                        nn.LeakyReLU(inplace=True), nn.Linear(256, n_light))
        # Keep the initialization order of the retained heads identical to V3.
        if not predict_height:
            del self.height_head
        if not predict_bbox:
            del self.bbox_head

    def forward(self, x, height_cm=None, use_geometry=False, *, external_images=None):
        H, W = x.shape[-2:]
        B = x.shape[0]
        if external_images is None:
            feats = self.encoder(x)
            external_light = None
        else:
            mixed = self.encoder(torch.cat((x, external_images), dim=0))
            feats = [feature[:B] for feature in mixed]
            outside = self.gap(mixed[-1][B:]).flatten(1)
            external_light = self.light_head(self.head_feat(outside))
        f1, f2, f3, f4, f5 = feats[-5], feats[-4], feats[-3], feats[-2], feats[-1]

        # ----- depth decoder -----
        d = self.up1(f5, f4)
        d = self.up2(d, f3)
        d = self.up3(d, f2)
        d = self.up4(d, f1)
        if self.full_resolution_depth:
            d = self.up5(d, x)
        depth = self.depth_head(d)
        depth = F.interpolate(depth, size=(H, W), mode="bilinear", align_corners=False)
        depth = F.softplus(depth)              # depth > 0 (meter)
        depth = depth.clamp(min=self.min_depth, max=self.max_depth)  # batasan realistis

        # ----- global head -----
        g = self.gap(f5).flatten(1)
        g = self.head_feat(g)
        M, K = self.max_objects, self.n_keypoints

        obj         = self.obj_head(g).view(B, M)                       # [B,M] logit
        kpt_reg     = torch.sigmoid(self.kpt_head(g)).view(B, M, K, 2)  # [B,M,K,2]
        if self.signal_hierarchical:
            presence = self.signal_presence(g).squeeze(1)
            color = F.log_softmax(self.signal_color(g), dim=1)
            light = torch.stack((F.logsigmoid(-presence),
                                 F.logsigmoid(presence) + color[:, 0],
                                 F.logsigmoid(presence) + color[:, 1]), dim=1)
        elif self.signal_fpn:
            p5 = self.signal_lateral5(f5)
            p4 = self.signal_lateral4(f4) + F.interpolate(p5, size=f4.shape[-2:], mode="nearest")
            p3 = self.signal_lateral3(f3) + F.interpolate(p4, size=f3.shape[-2:], mode="nearest")
            light = self.signal_fpn_head(F.adaptive_avg_pool2d(
                F.leaky_relu(self.signal_fpn_smooth(p3)), (4, 2)))
        elif self.signal_attention:
            feature = F.leaky_relu(self.signal_project(f3))
            weights = self.signal_score(feature).flatten(2).softmax(dim=-1)
            pooled = (feature.flatten(2) * weights).sum(dim=-1)
            light = self.signal_attention_head(pooled)
        elif self.signal_multiscale:
            light_features = torch.cat([self.gap(feature).flatten(1)
                                        for feature in (f3, f4, f5)], dim=1)
            light = self.light_head(self.signal_fuse(light_features))
        elif self.signal_separate_projection:
            light = self.light_head(self.signal_projection(self.gap(f5).flatten(1)))
        else:
            light = self.light_head(g)                                   # [B,n_light]

        out = {
            "depth": depth, 
            "objectness": obj,
            "keypoints_reg": kpt_reg, 
            "light": light,
        }
        if external_light is not None:
            out["external_light"] = external_light
        if self.signal_embedding and self.training:
            out["signal_embedding"] = g
        if hasattr(self, "bbox_head"):
            out["bbox"] = torch.sigmoid(self.bbox_head(g)).view(B, M, 4)
        if hasattr(self, "height_head"):
            out["log_height"] = self.height_head(g)

        # for pred_key in out.keys(): 
        #     print(f"{pred_key} : {out[pred_key].min()} {out[pred_key].max()} {out[pred_key].mean()}")

        # ----- jalur geometry (opsional) -----
        # saat deployment height tak diketahui -> pakai height prediksi model
        if use_geometry:
            if height_cm is None and "log_height" not in out:
                raise ValueError("Geometry mode requires an explicit camera height")
            h_use = height_cm if height_cm is not None else torch.exp(out["log_height"])
            out["keypoints_geo"] = self._geometry_keypoints(kpt_reg, depth, h_use)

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
