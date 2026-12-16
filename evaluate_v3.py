"""
evaluate_v3.py

Evaluasi model v3 di split test (atau val). Depth SELALU dibandingkan ke GT sensor,
apa pun sumber depth saat training (gt / pseudo).

Metrik keypoint (koordinat dalam piksel gambar 256x512):
    kpt_px_idx     : jarak titik ke-j prediksi vs titik ke-j GT, dengan urutan GT
                     sama seperti saat model dilatih (raw / canonical).
    kpt_px_canon   : prediksi DAN GT sama-sama dikanonisasi ke [TL,TR,BL,BR] dulu.
                     -> adil untuk membandingkan model raw vs canonical.
    kpt_px_TL/TR/BL/BR : kpt_px_canon per sudut.
    kpt_pck10      : fraksi titik (canonical) dengan error < 10 px.
    kpt_spread     : rata-rata jarak antar 4 titik prediksi / jarak antar 4 titik GT.
                     ~1 = normal, << 1 = titik-titik mengkerut / collapse.

Jalankan: python evaluate_v3.py  -> semua checkpoint v3_* -> eval_results_v3.csv
"""

import os
import glob
import csv
import torch
from torch.utils.data import DataLoader

from dataset import CrossingDataset, collate_fn, IMG_SIZE
from entrance_depth import EntranceDepthMetrics
from entrance_distance import EntranceMetrics
from model import MultiTaskNet
from box_ops import cxcywh_to_xyxy, box_iou
from evaluate import compute_depth_metrics, compute_depth_metrics_zoned, ZONES
from kpt_order import canonicalize_tensor, CANON_NAMES
from geometry_supervision import to_raw_order

DEPTH_KEYS = ["RMSE", "RMSE_log", "AbsRel", "SqRel", "delta1", "delta2", "delta3"]
LIGHT_NAMES = ["No-Light", "Green", "Red"]
ANGLE_LENGTH_BANDS = (("lt32", 0, 32), ("32_to_lt64", 32, 64), ("ge64", 64, float("inf")))


def midpoint_angle_errors(predicted, target, min_target_length_px=None):
    """Return axial midpoint errors against named raw points in pixel coordinates."""
    pred_line = predicted[:, 2:].mean(1) - predicted[:, :2].mean(1)
    gt_line = target[:, 2:].mean(1) - target[:, :2].mean(1)
    lengths = gt_line.norm(dim=1)
    valid_gt = torch.isfinite(gt_line).all(1) & (lengths > 1e-6)
    if min_target_length_px is not None:
        valid_gt &= lengths >= min_target_length_px
    pred_line, gt_line = pred_line[valid_gt], gt_line[valid_gt]
    valid_pred = torch.isfinite(pred_line).all(1) & (pred_line.norm(dim=1) > 1e-6)
    pred_angle = torch.rad2deg(torch.atan2(-pred_line[:, 1], pred_line[:, 0]))
    gt_angle = torch.rad2deg(torch.atan2(-gt_line[:, 1], gt_line[:, 0]))
    errors = ((pred_angle - gt_angle + 90.) % 180. - 90.).abs()
    return torch.where(valid_pred, errors, 90.), (~valid_pred).sum().item()


def direct_angle_errors(vectors, target):
    """Compare doubled-angle vectors and named raw targets in image pixels."""
    line = target[:, 2:].mean(1) - target[:, :2].mean(1)
    lengths = line.norm(dim=1)
    valid = torch.isfinite(line).all(1) & (lengths > 1e-6)
    vectors, line = vectors[valid], line[valid]
    valid_prediction = torch.isfinite(vectors).all(1) & (vectors.norm(dim=1) > 1e-6)
    prediction = 0.5 * torch.rad2deg(torch.atan2(vectors[:, 1], vectors[:, 0]))
    truth = torch.rad2deg(torch.atan2(-line[:, 1], line[:, 0]))
    errors = ((prediction - truth + 90.) % 180. - 90.).abs()
    return torch.where(valid_prediction, errors, 90.), lengths[valid], (~valid_prediction).sum().item()


def summarize_direct_angle(batches, final_breakdown, angle_length_breakdown):
    errors = torch.cat([batch[0] for batch in batches]) if batches else torch.empty(0)
    lengths = torch.cat([batch[1] for batch in batches]) if batches else torch.empty(0)
    result = {
        "direct_angle_mae_deg": errors.mean().item() if errors.numel() else None,
        "direct_angle_count": errors.numel(),
        "direct_angle_invalid_predictions": sum(row[2] for row in batches),
    }
    if final_breakdown:
        nonshort = errors[lengths >= 32]
        result["direct_angle_nonshort_mae_deg"] = nonshort.mean().item() if nonshort.numel() else None
        result["direct_angle_nonshort_count"] = nonshort.numel()
    if angle_length_breakdown:
        for label, lower, upper in ANGLE_LENGTH_BANDS:
            selected = errors[(lengths >= lower) & (lengths < upper)]
            key = f"direct_angle_{label}"
            result[f"{key}_count"] = selected.numel()
            result[f"{key}_mae_deg"] = selected.mean().item() if selected.numel() else None
            result[f"{key}_p90_deg"] = torch.quantile(selected, 0.9).item() if selected.numel() else None
    return result


def _pairwise_mean(xy):
    """xy [N,4,2] -> rata-rata jarak antar 6 pasang titik, [N]."""
    d = torch.cdist(xy, xy)                     # [N,4,4]
    iu = torch.triu_indices(4, 4, offset=1)
    return d[:, iu[0], iu[1]].mean(-1)


def signal_metrics(light_cm, include_test_metrics=True):
    res = {}
    tot = light_cm.sum().item()
    res["light_acc"] = light_cm.diag().sum().item() / max(tot, 1)
    recalls = [light_cm[i, i].item() / light_cm[i].sum().item()
               for i in range(3) if light_cm[i].sum() > 0]
    res["light_bal_acc"] = sum(recalls) / max(len(recalls), 1)
    # per kelas: precision, recall (= akurasi per kelas), F1, support
    f1s = []
    for i, nm in enumerate(LIGHT_NAMES):
        tp = light_cm[i, i].item(); sup = light_cm[i].sum().item(); npred = light_cm[:, i].sum().item()
        prec = tp / npred if npred else 0.0
        rec = tp / sup if sup else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if sup and (prec + rec) > 0 else 0.0
        res[f"light_{nm}_precision"] = prec; res[f"light_{nm}_recall"] = rec
        res[f"light_{nm}_f1"] = f1; res[f"light_{nm}_support"] = sup
        if sup:
            f1s.append(f1)
    if include_test_metrics:
        res["light_macro_f1"] = sum(f1s) / max(len(f1s), 1)
    res["light_cm"] = light_cm.tolist()          # baris = GT, kolom = prediksi
    return res


@torch.no_grad()
def evaluate_model(model, ds, device, batch_size=8, num_workers=4, include_test_metrics=True,
                   final_breakdown=False, entrance_breakdown=False, angle_length_breakdown=False, named_angle=False,
                   common_entrance=False):
    model.eval()
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, collate_fn=collate_fn)
    H, W = IMG_SIZE
    scale = torch.tensor([W, H], dtype=torch.float32, device=device)

    dsum = {k: 0.0 for k in DEPTH_KEYS}; dn = 0
    final_breakdown = final_breakdown and include_test_metrics
    zones = (*ZONES, (2, 5)) if final_breakdown else ZONES
    zlabels = [f"{int(a)}-{int(b)}m" for a, b in zones]
    zsum = {z: {} for z in zlabels}; zn = {z: 0 for z in zlabels}
    iou_sum = iou_n = 0.0
    light_cm = torch.zeros(3, 3, dtype=torch.long)
    kidx_sum = kcan_sum = kn = pck = 0.0
    corner_sum = torch.zeros(4); spread_sum = spread_n = 0.0
    height_errors=[];object_cm=torch.zeros(4,dtype=torch.long)
    measure_angle = include_test_metrics and getattr(ds, 'kpt_order', None) == 'raw'
    entrance = EntranceDepthMetrics() if entrance_breakdown else None
    scalar = getattr(model, "entrance_regression", False)
    common_distance = EntranceMetrics() if common_entrance else None
    angle_sum, angle_count, invalid_predictions = 0., 0, 0
    nonshort_sum, nonshort_count = 0., 0
    bands = {label: [] for label, _, _ in ANGLE_LENGTH_BANDS} if angle_length_breakdown else {}
    direct_batches = [] if include_test_metrics and hasattr(model, "angle_head") else None
    midpoint_output = hasattr(model, "midpoint_head")

    for batch in dl:
        for k in batch:
            if torch.is_tensor(batch[k]):
                batch[k] = batch[k].to(device)
        out = model(batch["image"])
        if common_distance is not None:
            common_distance.add(out, batch)
        B = batch["image"].shape[0]
        if "log_height" in out:
            height_errors.extend((out['log_height'].float().exp()-batch['height_cm']).abs().flatten().cpu().tolist())
        predicted=out['objectness'].sigmoid()>=.5;target=batch['obj_mask']>.5
        object_cm+=torch.tensor([(predicted&target).sum().item(),(predicted&~target).sum().item(),(~predicted&target).sum().item(),(~predicted&~target).sum().item()])

        # ---- depth vs GT sensor, per gambar ----
        for b in range(0 if scalar else B):
            mask = batch["depth_mask"][b:b+1] > 0.5
            m = compute_depth_metrics(out["depth"][b:b+1], batch["depth"][b:b+1], mask)
            if m is not None:
                for k in DEPTH_KEYS:
                    dsum[k] += m[k]
                dn += 1
            zm = compute_depth_metrics_zoned(out["depth"][b:b+1], batch["depth"][b:b+1], mask,
                                             zones=zones)
            for z, v in zm.items():
                if v is not None:
                    for k, x in v.items():
                        zsum[z][k] = zsum[z].get(k, 0.0) + x
                    zn[z] += 1

        # ---- bbox ----
        slot = batch["obj_mask"] > 0.5
        if "bbox" in out:
            iou = box_iou(cxcywh_to_xyxy(out["bbox"]), cxcywh_to_xyxy(batch["bbox"]))
            iou_sum += iou[slot].sum().item(); iou_n += slot.sum().item()

        # ---- light (confusion matrix) ----
        pl = out["light"].argmax(1).cpu(); gl = batch["light"].cpu()
        for g, p in zip(gl.tolist(), pl.tolist()):
            light_cm[g, p] += 1

        # ---- keypoint: hanya slot terisi dengan 4 titik visible ----
        vis_all = (batch["keypoints"][..., 2] > 0.5).all(-1)          # [B,M]
        sel = slot & vis_all
        points = out["midpoints_reg"].repeat_interleave(2, dim=-2) if midpoint_output else out["keypoints_reg"]
        if entrance is not None:
            entrance.add(points, batch.get("raw_keypoints", batch["keypoints"]),
                         out["depth"], batch["depth"], batch["depth_mask"], sel,
                         raw_order=batch.get("raw_order") if not midpoint_output else None)
        if sel.any():
            pr = points[sel] * scale
            gt = batch["keypoints"][sel][..., :2] * scale
            if include_test_metrics and (measure_angle or "raw_keypoints" in batch):
                raw_gt = batch.get("raw_keypoints", batch["keypoints"])[sel][..., :2] * scale
                angle_pr = pr
                if named_angle and not midpoint_output and "raw_order" in batch:
                    angle_pr = to_raw_order(pr, batch["raw_order"][sel])
                errors, invalid = midpoint_angle_errors(angle_pr, raw_gt)
                angle_sum += errors.sum().item()
                angle_count += errors.numel()
                invalid_predictions += invalid
                if bands:
                    lengths = (raw_gt[:, 2:].mean(1) - raw_gt[:, :2].mean(1)).norm(dim=1)
                    valid_lengths = lengths[torch.isfinite(lengths) & (lengths > 1e-6)]
                    for label, lower, upper in ANGLE_LENGTH_BANDS:
                        bands[label].append(errors[(valid_lengths >= lower) & (valid_lengths < upper)].cpu())
                if final_breakdown:
                    nonshort, _ = midpoint_angle_errors(angle_pr, raw_gt, min_target_length_px=32)
                    nonshort_sum += nonshort.sum().item()
                    nonshort_count += nonshort.numel()
                if direct_batches is not None:
                    direct_errors, direct_lengths, direct_invalid = direct_angle_errors(out["angle_vector"][sel], raw_gt)
                    direct_batches.append((direct_errors.cpu(), direct_lengths.cpu(), direct_invalid))
            if midpoint_output:
                continue
            d_idx = (pr - gt).norm(dim=-1)                             # [N,4]
            pr_c, gt_c = canonicalize_tensor(pr), canonicalize_tensor(gt)
            d_can = (pr_c - gt_c).norm(dim=-1)
            kidx_sum += d_idx.sum().item(); kcan_sum += d_can.sum().item()
            kn += d_can.numel(); pck += (d_can < 10).sum().item()
            corner_sum += d_can.sum(0).cpu()
            ratio = _pairwise_mean(pr) / _pairwise_mean(gt).clamp(min=1e-6)
            spread_sum += ratio.sum().item(); spread_n += ratio.numel()

    res = {}
    if not scalar:
        res.update({k: dsum[k] / max(dn, 1) for k in DEPTH_KEYS})
        for z in zlabels:
            for k in ["RMSE", "delta1", "AbsRel"]:
                res[f"{z}_{k}"] = zsum[z][k] / zn[z] if zn[z] else float("nan")
    if common_distance is not None:
        res.update(common_distance.summary())
    if hasattr(model, "bbox_head"):
        res["mean_iou"] = iou_sum / max(iou_n, 1)
    res.update(signal_metrics(light_cm, include_test_metrics))
    if include_test_metrics:
        res.update(point_angle_mae_deg=angle_sum / angle_count if angle_count else None,
                   point_angle_count=angle_count,
                   point_angle_invalid_predictions=invalid_predictions)
    if final_breakdown:
        res.update(point_angle_nonshort_mae_deg=nonshort_sum / nonshort_count if nonshort_count else None,
                   point_angle_nonshort_count=nonshort_count)
        if not scalar:
            res["2-5m_image_count"] = zn["2-5m"]
    for label, values in bands.items():
        errors = torch.cat(values) if values else torch.empty(0)
        res[f"angle_{label}_count"] = errors.numel()
        res[f"angle_{label}_mae_deg"] = errors.mean().item() if errors.numel() else None
        res[f"angle_{label}_p90_deg"] = torch.quantile(errors, 0.9).item() if errors.numel() else None
    if direct_batches is not None:
        res.update(summarize_direct_angle(direct_batches, final_breakdown, angle_length_breakdown))
    if not midpoint_output:
        res["kpt_px_idx"] = kidx_sum / max(kn, 1)
        res["kpt_px_canon"] = kcan_sum / max(kn, 1)
        n_obj = kn / 4 if kn else 1
        for i, nm in enumerate(CANON_NAMES):
            res[f"kpt_px_{nm}"] = corner_sum[i].item() / max(n_obj, 1)
        res["kpt_pck10"] = pck / max(kn, 1)
        res["kpt_spread"] = spread_sum / max(spread_n, 1)
    if hasattr(model, "height_head"):
        res['height_mae_cm']=sum(height_errors)/max(len(height_errors),1)
        res['height_rmse_cm']=(sum(e*e for e in height_errors)/max(len(height_errors),1))**.5
    tp,fp,fn,tn=object_cm.tolist()
    res.update(objectness_tp=tp,objectness_fp=fp,objectness_fn=fn,objectness_tn=tn,
               objectness_precision=tp/max(tp+fp,1),objectness_recall=tp/max(tp+fn,1),objectness_f1=2*tp/max(2*tp+fp+fn,1))
    if entrance is not None:
        res.update(entrance.summary())
    return res


def parse_v3_name(fname):
    """v3_{gt|pseudo}_{raw|canonical}_{encoder}_{loss}_last.pt"""
    stem = os.path.basename(fname).replace("_last.pt", "").replace('_best.pt','').replace(".pt", "")
    parts = stem.split("_")
    depth_source, kpt_order = parts[1], parts[2]
    loss = parts[-1]
    encoder = "_".join(parts[3:-1])
    return {"name": stem, "depth_source": depth_source, "kpt_order": kpt_order,
            "encoder": encoder, "loss": loss}


def evaluate_ckpt(path, csv_path="dataset_v3.csv", coco_json="ds_v3/_annotations.coco.json",
                  split="test", device=None, max_objects=4, num_workers=4, final_breakdown=False,
                  model_options=None, entrance_breakdown=False, angle_length_breakdown=False, named_angle=False,
                  common_entrance=False, checkpoint_name=None):
    if entrance_breakdown and split != "test":
        raise ValueError("Entrance diagnostics are restricted to the test split")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    info = parse_v3_name(checkpoint_name or path)
    ds = CrossingDataset(csv_path, split, coco_json, use_teacher=False,
                         max_objects=max_objects, kpt_order=info["kpt_order"],
                         return_raw_keypoints=(split == "test" or common_entrance) and info["kpt_order"] == "canonical",
                         return_raw_order=(entrance_breakdown or named_angle or common_entrance)
                         and info["kpt_order"] == "canonical")
    model = MultiTaskNet(encoder_name=info["encoder"], pretrained=False,
                         max_objects=max_objects, **(model_options or {})).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    res = evaluate_model(model, ds, device, num_workers=num_workers,
                         include_test_metrics=split == "test" or common_entrance, final_breakdown=final_breakdown,
                         entrance_breakdown=entrance_breakdown, angle_length_breakdown=angle_length_breakdown,
                         named_angle=named_angle, common_entrance=common_entrance)
    if common_entrance:
        res["parameters"] = sum(p.numel() for p in model.parameters())
    return {**info, "split": split, "n_samples": len(ds), **res}


def print_table(rows):
    cols = ["name", "delta1", "AbsRel", "RMSE", "mean_iou", "light_acc", "light_bal_acc",
            "light_macro_f1", "point_angle_mae_deg",
            "kpt_px_idx", "kpt_px_canon", "kpt_pck10", "kpt_spread"]
    print("  ".join(f"{c:>13s}" if c != "name" else f"{c:45s}" for c in cols))
    for r in rows:
        print("  ".join(f"{r[c]:45s}" if c == "name" else
                        f"{r[c]:13.4f}" if r.get(c) is not None else f"{'—':>13s}" for c in cols))


if __name__ == "__main__":
    ckpts = sorted(glob.glob("checkpoints/v3_*_last.pt"))
    print(f"ditemukan {len(ckpts)} checkpoint v3")
    rows = []
    for p in ckpts:
        r = evaluate_ckpt(p)
        rows.append(r)
        print(f"  done {r['name']}")
    if rows:
        with open("eval_results_v3.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print_table(rows)
        print("-> eval_results_v3.csv")
