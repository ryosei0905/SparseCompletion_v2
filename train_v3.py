"""
train_v3.py

Pola training v3 (dataset_v3.csv, 5000 frame). Grid 2 x 2:

    depth_source : "gt"     -> depth loss ke GT sensor (piksel valid saja)
                   "pseudo" -> depth loss ke pseudo label Depth-Anything-V2
                               (make_teacher_v3.py), di semua piksel; GT tidak dipakai
    kpt_order    : "raw"       -> keypoint urutan apa adanya dari anotasi
                   "canonical" -> keypoint diurutkan ke [TL, TR, BL, BR] (kpt_order.py)

Bbox / objectness / keypoint / light / height selalu dilatih dari label GT.
Setiap epoch dievaluasi di split val (depth vs GT sensor), setelah training
langsung dievaluasi di split test -> eval_results_v3.csv.

Nama: v3_{depth_source}_{kpt_order}_{encoder}_{loss}
    checkpoints/<nama>_last.pt , logs/<nama>.csv
"""

import os
import csv
import time
import json
import hashlib
from pathlib import Path
from local_runtime import configure_runtime, profile
configure_runtime()
import torch
from torch.utils.data import DataLoader

from dataset import CrossingDataset, collate_fn
from augmentation import TrainingAugmentation
from entrance_depth import entrance_depth_loss
from entrance_distance import distance_loss, raw_entrance_center
from geometry_supervision import geometry_losses, to_raw_order
from model import MultiTaskNet
from loss import SILogLoss, SoftDeltaLoss
from train import depth_loss_fn, detection_loss, height_loss
from train_teacher_only import depth_loss_teacher_only
from evaluate_v3 import evaluate_model, evaluate_ckpt, print_table

VAL_KEYS = ["delta1", "AbsRel", "mean_iou", "light_bal_acc", "kpt_px_idx", "kpt_px_canon", "kpt_spread"]


def run_name(cfg):
    return f"v3_{cfg['depth_source']}_{cfg['kpt_order']}_{cfg['encoder_name']}_{cfg['depth_loss_name']}"


def train(cfg, *, resume=None, epoch_hook=None, external_signal=None):
    assert cfg["depth_source"] in ("gt", "pseudo")
    name = run_name(cfg)
    device = cfg["device"]
    use_teacher = cfg["depth_source"] == "pseudo"
    scalar = cfg.get("model_options", {}).get("entrance_regression", False)
    entrance_settings = cfg.get("entrance_depth_settings")
    geometry_weights = cfg.get("geometry_weights", {})
    canonical = cfg["kpt_order"] == "canonical"
    named_angle = cfg.get("named_angle", False)
    detection_start = cfg["detection_start_epoch"]
    external_start = cfg.get("external_signal_start_epoch", detection_start)
    augmentation_profile = cfg.get("augmentation_profile")
    augmentation = TrainingAugmentation(augmentation_profile, cfg["seed"]) if augmentation_profile else None

    ds_kw = dict(max_objects=cfg["max_objects"], depth_min=1e-3, depth_max=20.0,
                 kpt_order=cfg["kpt_order"])
    train_ds = CrossingDataset(cfg["csv_path"], "train", cfg["coco_json"], use_teacher=use_teacher,
                               augmentation=augmentation,
                               return_raw_keypoints=(entrance_settings is not None or scalar) and canonical,
                               return_raw_order=bool(geometry_weights) and canonical,
                               **ds_kw)
    val_ds = CrossingDataset(cfg["csv_path"], "val", cfg["coco_json"], use_teacher=False,
                             return_raw_keypoints=(epoch_hook is not None or scalar) and canonical,
                             return_raw_order=named_angle and canonical,
                             **ds_kw)
    print(f"\n=== {name} ===\ntrain {len(train_ds)} | val {len(val_ds)} | "
          f"depth_source={cfg['depth_source']} | kpt_order={cfg['kpt_order']}")

    sampler_rng = torch.Generator() if epoch_hook else None
    sampler = torch.utils.data.RandomSampler(train_ds, generator=sampler_rng) if sampler_rng else None
    dl = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=sampler is None, sampler=sampler,
                    num_workers=cfg["num_workers"], collate_fn=collate_fn, drop_last=True,
                    persistent_workers=cfg["num_workers"] > 0,
                    generator=torch.Generator().manual_seed(cfg["seed"]) if epoch_hook else None)

    torch.manual_seed(cfg["seed"])
    model = MultiTaskNet(encoder_name=cfg["encoder_name"], pretrained=cfg["pretrained"] and resume is None,
                         max_objects=cfg["max_objects"], **cfg.get("model_options", {})).to(device)
    has_bbox = hasattr(model, "bbox_head")
    has_height = hasattr(model, "height_head")
    midpoint_output = hasattr(model, "midpoint_head")
    near_range = cfg.get("near_depth_range")
    scalar_near_range = cfg.get("entrance_near_range")
    aux_weight = cfg.get("entrance_aux_dense_weight")
    if model.entrance_aux_dense != (aux_weight is not None) or (aux_weight is not None and aux_weight <= 0):
        raise ValueError("A training-only dense decoder requires a positive auxiliary loss weight")
    if aux_weight is not None:
        aux_depth_fn = SoftDeltaLoss(near_range=scalar_near_range).to(device)
    if scalar and (entrance_settings is not None or near_range is not None):
        raise ValueError("Scalar entrance regression requires an entrance-only depth objective")
    if entrance_settings is not None and near_range is not None:
        raise ValueError("The entrance-only experiment uses uniformly weighted full-image depth")
    if near_range is not None:
        if cfg["depth_loss_name"] != "softdelta":
            raise ValueError("Near-range weighting requires SoftDeltaLoss")
        depth_fn = SoftDeltaLoss(near_range=near_range).to(device)
    elif not scalar:
        depth_fn = {"softdelta": SoftDeltaLoss, "silog": SILogLoss}[cfg["depth_loss_name"]]().to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"] * 10, epochs=cfg["epochs"],
                                                steps_per_epoch=len(dl), pct_start=0.3)
    start = 0
    if resume is not None:
        model.load_state_dict(resume["model"])
        opt.load_state_dict(resume["optimizer"])
        sched.load_state_dict(resume["scheduler"])
        torch.set_rng_state(resume["rng"])
        torch.cuda.set_rng_state_all(resume["cuda_rng"])
        start = resume["epoch"]

    log_dir=Path(cfg.get('log_dir',profile()['log_dir']));log_dir.mkdir(parents=True,exist_ok=True)
    os.makedirs(cfg["ckpt_dir"], exist_ok=True)
    log_f = open(log_dir/f'{name}.csv', "a" if start else "w", newline="",encoding='utf-8')
    log_w = csv.writer(log_f)
    entrance_column = ["depth_entrance"] if entrance_settings is not None else []
    if aux_weight is not None:
        entrance_column.append("depth_aux_dense")
    geometry_columns = [f"geometry_{key}" for key in geometry_weights]
    external_columns = ["external_light"] if external_signal is not None else []
    val_keys = ([k for k in VAL_KEYS if k not in {"delta1", "AbsRel"}]
                + ["entrance_2-5m_MAE_m", "entrance_2-5m_RMSE_m", "entrance_2-5m_P90_m"] if scalar else VAL_KEYS)
    if not start:
        log_w.writerow(["epoch", "loss_total", "depth", "obj", "bbox", "iou", "kpt", "light", "height",
                        "lr", "det_active"] + entrance_column + [f"val_{k}" for k in val_keys] + ["sec"]
                       + geometry_columns + external_columns)

    history = []
    metadata=dict(config=cfg,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('.').glob('*.py')},
                  data_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [cfg['csv_path'],cfg['coco_json']]})
    (log_dir/f'{name}_config.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8',newline='\n')
    for epoch in range(start, cfg["epochs"]):
        t0 = time.time()
        if sampler_rng is not None:
            sampler_rng.manual_seed(cfg["seed"] * 1000 + epoch)
        if augmentation is not None:
            augmentation.epoch.fill_(epoch)
        model.train()
        use_det = epoch >= detection_start
        extra_batches = external_signal.batches(epoch) if external_signal is not None and epoch >= external_start else None
        agg = {k: 0.0 for k in ["total", "depth", "obj", "bbox", "iou", "kpt", "light", "height"]}
        agg.update(dict.fromkeys(geometry_columns + external_columns, 0.0))
        agg.update(dict.fromkeys(entrance_column, 0.0))
        n = 0
        for batch in dl:
            for k in batch:
                if torch.is_tensor(batch[k]):
                    batch[k] = batch[k].to(device, non_blocking=True)
            if scalar:
                fraction = max(0.0, min(1.0, (epoch + 1 - 5) / 15.0))
                out = model(batch["image"], entrance_truth=raw_entrance_center(batch), entrance_fraction=fraction,
                            return_aux_depth=aux_weight is not None)
                l_depth = distance_loss(out["entrance_distance"], batch, use_teacher=use_teacher,
                                        near_range=scalar_near_range)
            else:
                out = model(batch["image"])
                if use_teacher:
                    l_depth, _, _ = depth_loss_teacher_only(depth_fn, out["depth"], batch)
                else:
                    l_depth, _, _ = depth_loss_fn(depth_fn, out["depth"], batch, w_teacher=0.0)
            loss = cfg["w_depth"] * l_depth
            agg["depth"] += float(l_depth.detach())
            if aux_weight is not None:
                if use_teacher:
                    aux_depth, _, _ = depth_loss_teacher_only(aux_depth_fn, out["aux_depth"], batch)
                else:
                    aux_depth, _, _ = depth_loss_fn(aux_depth_fn, out["aux_depth"], batch, w_teacher=0.0)
                loss = loss + aux_weight * aux_depth
                agg["depth_aux_dense"] += float(aux_depth.detach())
            if entrance_settings is not None:
                local_depth = entrance_depth_loss(
                    out["depth"], batch, use_teacher=use_teacher,
                    radius=entrance_settings["radius"], min_pixels=entrance_settings["min_pixels"],
                    beta=entrance_settings["beta"],
                )
                loss = loss + entrance_settings["weight"] * local_depth
                agg["depth_entrance"] += float(local_depth.detach())

            if use_det:
                l_obj, l_bbox, l_kpt, l_light, _, _, iou = detection_loss(
                    out, batch, cfg["w_bbox_l1"], cfg["w_bbox_ciou"])
                l_h = height_loss(out, batch) if has_height else l_obj.new_zeros(())
                loss = (loss + cfg["w_obj"] * l_obj + cfg["w_bbox"] * l_bbox + cfg["w_kpt"] * l_kpt
                        + cfg["w_light"] * l_light + cfg["w_height"] * l_h)
                agg["obj"] += l_obj.item(); agg["bbox"] += l_bbox.item(); agg["iou"] += iou
                agg["kpt"] += l_kpt.item(); agg["light"] += l_light.item(); agg["height"] += l_h.item()
                if geometry_weights:
                    points = out["midpoints_reg"] if midpoint_output else out["keypoints_reg"]
                    if "raw_order" in batch and not midpoint_output:
                        points = to_raw_order(points, batch["raw_order"])
                    targets = batch.get("raw_keypoints", batch["keypoints"])
                    terms = geometry_losses(points, targets, batch["obj_mask"], geometry_weights,
                                            angle_vector=out.get("angle_vector"), midpoint_output=midpoint_output)
                    for key, term in terms.items():
                        loss = loss + geometry_weights[key] * term
                        agg[f"geometry_{key}"] += term.item()

            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            total = loss.item()
            if extra_batches is not None:
                extra = external_signal.loss(model, next(extra_batches), device)
                if not torch.isfinite(extra):
                    raise FloatingPointError("Nonfinite external signal loss")
                extra.backward()
                value = extra.item()
                agg["external_light"] += value
                total += value
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0,error_if_nonfinite=True)
            opt.step(); sched.step()
            agg["total"] += total; n += 1
            if cfg.get("max_steps") and n >= cfg["max_steps"]:
                break

        row = {k: agg[k] / max(n, 1) for k in agg}
        val = evaluate_model(model, val_ds, device, num_workers=cfg["num_workers"],
                             include_test_metrics=epoch_hook is not None,
                             final_breakdown=epoch_hook is not None, named_angle=named_angle, common_entrance=scalar)
        sec = time.time() - t0
        if scalar:
            rmse = val["entrance_2-5m_RMSE_m"]
            val_text = "--" if rmse is None else f"entrance 2-5m RMSE {rmse:.3f} m"
        else:
            val_text = f"d1 {val['delta1']:.3f} AbsRel {val['AbsRel']:.3f}"
        print(f"ep {epoch:02d} | loss {row['total']:.3f} depth {row['depth']:.3f}"
              + (f" entrance {row['depth_entrance']:.3f}" if entrance_settings is not None else "")
              + (f" kpt {row['kpt']:.4f}" if use_det else "")
              + (f" iou {row['iou']:.3f}" if use_det and has_bbox else "")
              + f" || val {val_text}"
              + (f" IoU {val['mean_iou']:.3f}" if has_bbox else "")
              + (f" kpt_canon {val['kpt_px_canon']:.1f}px spread {val['kpt_spread']:.2f}" if not midpoint_output else "")
              + f" | {sec:.0f}s", flush=True)
        log_w.writerow([epoch, row["total"], row["depth"], row["obj"], row["bbox"] if has_bbox else None,
                        row["iou"] if has_bbox else None, row["kpt"], row["light"],
                        row["height"] if has_height else None, opt.param_groups[0]["lr"], int(use_det)]
                       + [row[key] for key in entrance_column]
                       + [val.get(k) for k in val_keys] + [round(sec, 1)]
                       + [row[key] for key in geometry_columns + external_columns])
        log_f.flush()
        if epoch_hook is not None:
            epoch_hook(epoch + 1, model, opt, sched, val, row, sec)
        else:
            torch.save(model.state_dict(), os.path.join(cfg["ckpt_dir"], f"{name}_last.pt"))
            history.append(dict(epoch=epoch+1,**val))
            (log_dir/f'{name}_validation.json').write_text(json.dumps(history,indent=2),encoding='utf-8',newline='\n')

    log_f.close()
    if epoch_hook is not None:
        return
    (log_dir/f'{name}_selected.json').write_text(
        json.dumps(dict(epoch=cfg["epochs"], rule="last_epoch"), indent=2), encoding='utf-8')
    return os.path.join(cfg["ckpt_dir"], f"{name}_last.pt")


BASE_CFG = {
    "csv_path": "dataset_v3.csv",
    "coco_json": "ds_v3/_annotations.coco.json",
    "encoder_name": "efficientnet_b0",
    "pretrained": True,
    "max_objects": 4,
    "depth_loss_name": "softdelta",
    "detection_start_epoch": 5,
    "epochs": 50,
    "batch_size": 32,
    "lr": 3e-4,
    "num_workers": 4,
    "seed": 42,
    "device": "cuda",
    "ckpt_dir": "checkpoints",
    "w_depth": 1.0, "w_obj": 1.0, "w_bbox": 1.0, "w_bbox_l1": 1.0, "w_bbox_ciou": 1.0,
    "w_kpt": 5.0, "w_light": 1.0, "w_height": 1.0,
}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth_source", nargs="+", choices=['gt','pseudo'], default=["gt", "pseudo"])
    ap.add_argument("--kpt_order", nargs="+", choices=['raw','canonical'], default=["raw", "canonical"])
    ap.add_argument("--encoder", default=BASE_CFG["encoder_name"])
    ap.add_argument("--epochs", type=int, default=BASE_CFG["epochs"])
    ap.add_argument("--max_steps", type=int, default=0, help="smoke test: batasi step per epoch")
    ap.add_argument("--ckpt_dir", default=BASE_CFG["ckpt_dir"])
    ap.add_argument('--log_dir',default=profile()['log_dir'])
    ap.add_argument('--no_test',action='store_true',help='Train and save final-epoch weights without evaluating the test split')
    args = ap.parse_args()

    results = []
    for ds_src in args.depth_source:          # 1. GT depth langsung, 2. pseudo label DepthAnything
        for kord in args.kpt_order:           # tanpa / dengan info sudut TL,TR,BL,BR
            cfg = {**BASE_CFG, "depth_source": ds_src, "kpt_order": kord,
                   "encoder_name": args.encoder, "epochs": args.epochs,
                   "max_steps": args.max_steps, "ckpt_dir": args.ckpt_dir,
                   'log_dir':args.log_dir,
                   "detection_start_epoch": min(BASE_CFG["detection_start_epoch"], args.epochs - 1)}
            ckpt = train(cfg)
            if not args.no_test:
                results.append(evaluate_ckpt(ckpt, cfg["csv_path"], cfg["coco_json"], "test"))
                print_table(results[-1:])

    if args.no_test:raise SystemExit(0)
    out_csv = os.path.join(args.log_dir, "eval_results_v3.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader(); w.writerows(results)
    print("\n=== HASIL TEST ==="); print_table(results); print("->", out_csv)
