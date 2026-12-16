"""Read saved checkpoints and compare gradient directions without optimizer steps."""
from collections import defaultdict
from itertools import combinations, islice
from math import isfinite, sqrt
from statistics import mean

from filelock import FileLock
import torch
from torch.utils.data import DataLoader, RandomSampler

from aux_ablation import VARIANTS
from dataset import CrossingDataset, collate_fn
import final_baseline as baseline
from loss import SoftDeltaLoss
from model import MultiTaskNet
from pcgrad import TASKS, flat_gradients
from train import depth_loss_fn, detection_loss
from train_teacher_only import depth_loss_teacher_only
from zoned_depth_loss import zoned_rmse_for_batch


ZONED_WEIGHT = 0.25


def checkpoint_map(folder, seed):
    mapping = {int(p.stem.split("_")[-1]): p for p in (folder / f"seed_{seed}" / "epochs").glob("epoch_*.pt")}
    entry = baseline.read_json(folder / "selection_lock.json")["selected"][str(seed)]
    selected = folder / entry["evaluation_weights"]
    if baseline.digest(selected) != entry["sha256"]:
        raise ValueError(f"Selected checkpoint differs for {folder.name}, seed {seed}")
    mapping[entry["epoch"]] = selected
    return mapping


def task_losses(model, batch, cfg, depth_fn, use_teacher, zones_weight):
    out = model(batch["image"])
    if use_teacher:
        depth, _, _ = depth_loss_teacher_only(depth_fn, out["depth"], batch)
    else:
        depth, _, _ = depth_loss_fn(depth_fn, out["depth"], batch, w_teacher=0.0)
    if zones_weight:
        depth = depth + zones_weight * zoned_rmse_for_batch(out["depth"], batch, use_teacher=use_teacher)
    obj, _, kpt, light, *_ = detection_loss(out, batch, cfg["w_bbox_l1"], cfg["w_bbox_ciou"])
    return cfg["w_depth"] * depth, cfg["w_obj"] * obj + cfg["w_kpt"] * kpt, cfg["w_light"] * light


def measure(gradients, task_indices, tags):
    gram = (gradients @ gradients.T).tolist()
    if not all(isfinite(value) for row in gram for value in row):
        raise FloatingPointError(f"Nonfinite diagnostic gradient: {tags}")
    for i, j in combinations(task_indices, 2):
        norm_i, norm_j = sqrt(gram[i][i]), sqrt(gram[j][j])
        cosine = max(-1.0, min(1.0, gram[i][j] / (norm_i * norm_j))) if norm_i and norm_j else None
        yield dict(**tags, first_task=TASKS[i], second_task=TASKS[j], first_norm=norm_i, second_norm=norm_j,
                   cosine=cosine, conflict=None if cosine is None else int(cosine < 0))


def diagnose_checkpoint(dataset, model, depth_fn, checkpoint, seed, epoch, batches, use_teacher,
                        zones_weight, variant):
    cfg = baseline.BASE_CFG
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.train()
    torch.manual_seed(seed * 1000 + epoch)
    sampler = RandomSampler(dataset, generator=torch.Generator().manual_seed(seed * 1000 + epoch - 1))
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], sampler=sampler,
                        collate_fn=collate_fn, num_workers=0, drop_last=True)
    encoder = tuple(model.encoder.parameters())
    head = tuple(model.head_feat.parameters())
    encoder_size = sum(parameter.numel() for parameter in encoder)
    for step, batch in enumerate(islice(loader, batches), 1):
        batch = {key: value.to("cuda") if torch.is_tensor(value) else value for key, value in batch.items()}
        losses = task_losses(model, batch, cfg, depth_fn, use_teacher, zones_weight)
        gradients = flat_gradients(losses, encoder + head)
        del losses
        tags = dict(model=variant, seed=seed, epoch=epoch, batch=step)
        yield from measure(gradients[:, :encoder_size], (0, 1, 2), dict(**tags, scope="encoder"))
        yield from measure(gradients[:, encoder_size:], (1, 2), dict(**tags, scope="head_feat"))


def summarize(records):
    keys = ("model", "seed", "epoch", "scope", "first_task", "second_task")
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[key] for key in keys)].append(row)
    summary = []
    for fields, rows in groups.items():
        valid = [row for row in rows if row["cosine"] is not None]
        summary.append(dict(zip(keys, fields, strict=True), batches=len(rows), valid_pairs=len(valid),
                            conflict_fraction=mean(row["conflict"] for row in valid) if valid else None,
                            mean_cosine=mean(row["cosine"] for row in valid) if valid else None,
                            mean_first_norm=mean(row["first_norm"] for row in rows),
                            mean_second_norm=mean(row["second_norm"] for row in rows)))
    return summary


def diagnose(control, output, coco, condition, *, zoned, requested_epochs, batches):
    folders = {"main-only": control}
    if zoned is not None:
        folders["zoned-rmse"] = zoned
    checkpoints = {(variant, seed): checkpoint_map(folder, seed)
                   for variant, folder in folders.items() for seed in baseline.SEEDS}
    common = sorted(epoch for epoch in set.intersection(*(set(files) for files in checkpoints.values()))
                    if epoch > baseline.BASE_CFG["detection_start_epoch"])
    if not common:
        raise ValueError("No checkpoint epoch is available for every requested model and seed")
    epochs = sorted(set(requested_epochs or [common[0], common[len(common) // 2], common[-1]]))
    if set(epochs) - set(common):
        raise ValueError(f"Requested epochs lack matched saved checkpoints. Available epochs: {common}")
    mode = "paired-zoned" if zoned is not None else "main-only"
    destination = output / "diagnostics" / f"{mode}-epochs-{'-'.join(map(str, epochs))}-batches-{batches}"
    destination.mkdir(parents=True, exist_ok=True)
    with FileLock(str(destination / "run.lock"), timeout=0):
        print(f"Diagnostic epochs {epochs} over matched checkpoints; {batches} batches per checkpoint", flush=True)
        use_teacher = condition.startswith("pseudo/")
        cfg = baseline.BASE_CFG
        dataset = CrossingDataset(str(control / "final_dataset.csv"), "train", str(coco), use_teacher=use_teacher,
                                  kpt_order=condition.split("/")[1], max_objects=cfg["max_objects"],
                                  depth_min=1e-3, depth_max=20.0)
        model = MultiTaskNet(encoder_name=cfg["encoder_name"], pretrained=False,
                             max_objects=cfg["max_objects"], **VARIANTS["main-only"]).cuda()
        depth_fn = SoftDeltaLoss().cuda()
        records = []
        sources = []
        for (variant, seed), files in checkpoints.items():
            for epoch in epochs:
                checkpoint = files[epoch]
                sources.append(dict(model=variant, seed=seed, epoch=epoch, sha256=baseline.digest(checkpoint)))
                records.extend(diagnose_checkpoint(
                    dataset, model, depth_fn, checkpoint, seed, epoch, batches, use_teacher,
                    ZONED_WEIGHT if variant == "zoned-rmse" else 0.0, variant))
                print(f"Diagnosed {variant} / seed {seed} / epoch {epoch}", flush=True)
        for filename, rows in (("batches.csv", records), ("summary.csv", summarize(records))):
            temporary = destination / f"{filename}.tmp"
            temporary.write_bytes(baseline.csv_data(rows))
            temporary.replace(destination / filename)
        baseline.write_json(destination / "diagnostic.json", dict(
            condition=condition, mode=mode, batches=batches, epochs=epochs, checkpoints=sources,
            dataset_sha256=baseline.digest(control / "final_dataset.csv"), format="fp32",
        ))
        print(f"Gradient diagnostics: {destination / 'summary.csv'}", flush=True)
