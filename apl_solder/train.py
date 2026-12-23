import hashlib
import json
import random
import shutil

import numpy as np
import torch
from sklearn import metrics as m
from torch.utils.data import DataLoader

from .data import Pairs, has_both_pairs, split, write
from .model import SolderSiameseNet, logits, objective


def load(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = SolderSiameseNet(dict(ck["config"], pretrained=False))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


@torch.no_grad()
def predict(model, loader, c, device):
    model.eval()
    preds = []
    labels = []
    loss = 0
    for l, r, y in loader:
        out = model(l.to(device), r.to(device))
        loss += objective(out, y.to(device), c).item() * len(y)
        preds.append(logits(out).sigmoid().cpu())
        labels.append(y)
    p = torch.cat(preds).numpy()
    if not np.isfinite(p).all():
        raise ValueError("nonfinite prediction")
    return torch.cat(labels).numpy().astype(int), p, loss / len(p)


def calibrate(y, p, c):
    if c["thresholds"] is not None:
        t = c["thresholds"]
        if len(t) != 3 or not all(0 <= v <= 1 for v in t):
            raise ValueError("invalid thresholds")
        return t

    def threshold(a, b):
        if len(np.unique(a)) < 2:
            raise ValueError(
                "validation requires both classes for pooled side and pair calibration"
            )
        precision, recall, t = m.precision_recall_curve(a, b)
        return float(
            t[
                np.argmax(
                    (5 * precision * recall / (4 * precision + recall + 1e-12))[:-1]
                )
            ]
        )

    side = threshold(y[:, :2].flatten(), p[:, :2].flatten())
    return [side, side, threshold(y[:, 2], p[:, 2])]


def train(src, out, c, device, resume):
    import matplotlib.pyplot as plt

    seed = c["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    tr, va, te = split(src, c, for_training=True)
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    write(
        out / "split.csv",
        [
            dict(r, split=s)
            for s, part in zip(("train", "val", "test"), (tr, va, te))
            for r in part
        ],
    )
    for name, part in zip(("train", "val", "test"), (tr, va, te)):
        unequal = sum(r["pair_label"] for r in part)
        print(f"{name}: pair_label 0={len(part) - unequal}, 1={unequal}", flush=True)
    if c["thresholds"] is None and not has_both_pairs(va):
        raise ValueError(
            f"Cannot calibrate: validation needs pair_label 0 (00/11) and 1 (01/10). "
            f"Check {out / 'split.csv'} and add missing pairs across independent "
            f"{c['group']} groups. Fixed thresholds bypass calibration only."
        )
    trainloader = DataLoader(
        Pairs(tr, src.parent, c, True), c["batch_size"], shuffle=True
    )
    val = DataLoader(Pairs(va, src.parent, c), c["batch_size"])
    if resume:
        model, ck = load(resume, device)
        if ck["digest"] != digest or ck["config"] != c:
            raise ValueError("resume requires same manifest and config")
    else:
        model = SolderSiameseNet(c).to(device)
    opt = torch.optim.AdamW(
        [
            dict(params=model.encoder.parameters(), lr=c["backbone_lr"]),
            dict(
                params=[
                    v
                    for k, v in model.named_parameters()
                    if not k.startswith("encoder.")
                ],
                lr=c["head_lr"],
            ),
        ],
        weight_decay=c["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, c["epochs"])
    amp = c["amp"] and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best = float("inf")
    history = []
    stale = 0
    if resume:
        opt.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if amp and ck["scaler"]:
            scaler.load_state_dict(ck["scaler"])
        history, best, stale = ck["history"], ck["best"], ck["stale"]
        torch.set_rng_state(ck["rng"])
        previous = resume.with_name("best.pt")
        if previous.exists():
            shutil.copyfile(previous, out / "best.pt")
        else:
            best = float("inf")
    for epoch in range(len(history), c["epochs"]):
        model.train()
        active = epoch >= c["freeze_epochs"]
        model.encoder.requires_grad_(active).train(active)
        total = 0
        for l, r, y in trainloader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                loss = objective(model(l.to(device), r.to(device)), y.to(device), c)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(y)
        scheduler.step()
        y, p, v = predict(model, val, c, device)
        thresholds = calibrate(y, p, c)
        history.append(dict(epoch=epoch + 1, train=total / len(tr), val=v))
        print(history[-1], flush=True)
        write(out / "history.csv", history)
        improved = v < best
        stale = 0 if improved else stale + 1
        best = min(v, best)
        state = dict(
            model=model.state_dict(),
            config=c,
            digest=digest,
            thresholds=thresholds,
            history=history,
            best=best,
            stale=stale,
            rng=torch.get_rng_state(),
            optimizer=opt.state_dict(),
            scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),
        )
        for name in ["best", "last"] if improved else ["last"]:
            torch.save(state, out / (name + ".tmp"))
            (out / (name + ".tmp")).replace(out / (name + ".pt"))
        if stale >= c["patience"]:
            break
    for k in ("train", "val"):
        plt.plot([r[k] for r in history], label=k)
    plt.legend()
    plt.savefig(out / "training_curve.png")
    plt.close()


def decide(p, t):
    if not np.isfinite(p).all():
        return "REVIEW"
    if p[0] >= t[0] or p[1] >= t[1]:
        return "NG"
    return "REVIEW" if p[2] >= t[2] else "OK"


def evaluate(src, out, model, ck, device):
    import matplotlib.pyplot as plt

    c = ck["config"]
    t = ck["thresholds"]
    if ck["digest"] != hashlib.sha256(src.read_bytes()).hexdigest():
        raise ValueError("manifest changed")
    data = split(src, c)[2]
    y, p, _ = predict(
        model, DataLoader(Pairs(data, src.parent, c), c["batch_size"]), c, device
    )
    status = np.array([decide(row, t) for row in p])
    write(
        out / "predictions.csv",
        [
            dict(r, left=float(a), right=float(b), pair=float(d), result=s)
            for r, (a, b, d), s in zip(data, p, status)
        ],
    )
    report = dict(thresholds=t)
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    roc, ra = plt.subplots()
    pr, pa = plt.subplots()
    tasks = [(y[:, i], p[:, i], p[:, i] >= t[i]) for i in range(3)]
    tasks.append((y[:, :2].max(1), (p[:, :2] - t[:2]).max(1), status == "NG"))
    for name, (a, b, h), ax in zip(
        ["left", "right", "pair", "component_binary"], tasks, axes.flat
    ):
        cm = m.confusion_matrix(a, h, labels=[0, 1])
        tn, fp, fn, tp = map(int, cm.ravel())
        m.ConfusionMatrixDisplay(cm).plot(ax=ax, colorbar=False)
        ax.set_title(name)
        precision, recall, f1, _ = m.precision_recall_fscore_support(
            a, h, average="binary", zero_division=0
        )
        result = dict(
            accuracy=m.accuracy_score(a, h),
            precision=precision,
            recall=recall,
            f1=f1,
            confusion=cm.tolist(),
            escape=fn / (fn + tp) if fn + tp else None,
            overkill=fp / (fp + tn) if fp + tn else None,
            roc_auc=None,
            pr_auc=None,
        )
        if len(set(a)) == 2:
            x, z, _ = m.precision_recall_curve(a, b)
            result.update(roc_auc=m.roc_auc_score(a, b), pr_auc=m.auc(z, x))
            m.RocCurveDisplay.from_predictions(a, b, ax=ra, name=name)
            m.PrecisionRecallDisplay.from_predictions(a, b, ax=pa, name=name)
        report[name] = result
    for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        sub = status[(y[:, 0] == a) & (y[:, 1] == b)]
        report[f"{a}{b}"] = {s: int(sum(sub == s)) for s in ("OK", "NG", "REVIEW")}
    ng = y[:, :2].any(1)
    report["released_ng_rate"] = (
        float((status[ng] == "OK").mean()) if ng.any() else None
    )
    for f, name in zip([fig, roc, pr], ["confusion_matrix", "roc_curve", "pr_curve"]):
        f.tight_layout()
        f.savefig(out / (name + ".png"))
        plt.close(f)
    (out / "metrics.json").write_text(json.dumps(report, indent=2, default=float))
