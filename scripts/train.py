"""Train or apply a binary ECG classifier for label1 vs label2."""
import argparse
import csv
import math
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.decomposition import PCA
from torch import nn
from torch.nn import functional as F

from encode import load_echo, safe_id


CLASSES = ("label1", "label2")
SHARED = ("measurements", "morphology", "template", "amplitudes")
SIGNAL = ("echo", "concepts")
IMAGE = ("pulse",)
BLOCKS = SHARED + SIGNAL + IMAGE


def read_features(folder, ids):
    keys = (*BLOCKS, "prefix", "adapter_input")
    arrays = {k: [] for k in keys}
    for rid in ids:
        with np.load(folder / (safe_id(rid) + ".npz"), allow_pickle=False) as record:
            if record["record_id"].item() != rid:
                raise ValueError(f"Mismatched record identifier in {rid}.npz")
            for k in keys:
                arrays[k].append(record[k])
    return {k: torch.from_numpy(np.stack(rows)).float() for k, rows in arrays.items()}


def source_groups(rows):
    names = [r["label"] for r in rows]
    if set(names) != set(CLASSES):
        raise ValueError("Use both label1 and label2 in the training manifest.")
    labels = np.array([CLASSES.index(name) for name in names])
    sites = np.array([r.get("site_id", "default") for r in rows])
    patients = np.array([r.get("patient_id", r["record_id"]) for r in rows])
    if "" in patients or "" in sites:
        raise ValueError("Supply patient_id and site_id for training groups.")
    for patient in np.unique(patients):
        mask = patients == patient
        if len(set(labels[mask])) > 1 or len(set(sites[mask])) > 1:
            raise ValueError("Each patient_id must have one training class and one source site.")
    weights = np.zeros(len(rows))
    for c in range(len(CLASSES)):
        groups = [np.flatnonzero((labels == c) & (sites == s)) for s in np.unique(sites[labels == c])]
        sizes = np.sqrt([len(np.unique(patients[g])) for g in groups])
        for g, mass in zip(groups, sizes / sizes.sum()):
            _, index, counts = np.unique(patients[g], return_inverse=True, return_counts=True)
            weights[g] = mass / len(counts) / counts[index]
    return labels, np.unique(sites, return_inverse=True)[1], weights / weights.sum()


def fit_projection(array, key):
    x = array.numpy().astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        low, median, high = np.nan_to_num(np.nanpercentile(x, [.5, 50, 99.5], axis=0))
    x = np.clip(np.where(np.isfinite(x), x, median), low, high)
    mean, sd = x.mean(0), x.std(0)
    sd[sd < 1e-7] = 1.
    z = (x - mean) / sd
    centre, components = np.zeros(x.shape[1]), np.empty((0, x.shape[1]))
    if x.shape[1] > 48:
        width = 28 if key in ("template", "morphology", "echo", "pulse") else 16
        pca = PCA(n_components=min(width, len(x) - 1, x.shape[1]), svd_solver="randomized",
                  iterated_power=4, random_state=743).fit(z)
        centre, components = pca.mean_, pca.components_
        z = pca.transform(z)
    scale = max(float(np.sqrt((z ** 2).sum(1).mean())), 1e-6)
    return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in
            dict(low=low, median=median, high=high, mean=mean, sd=sd, centre=centre,
                 components=components, scale=scale).items()}


class Projection(nn.Module):
    def __init__(self, params):
        super().__init__()
        for k, v in params.items():
            self.register_buffer(k, v)
        self.width = len(self.components) or len(self.mean)

    def forward(self, x):
        filled = torch.where(torch.isfinite(x), x, self.median)
        z = (torch.clamp(filled, min=self.low, max=self.high) - self.mean) / self.sd
        if self.components.numel():
            z = (z - self.centre) @ self.components.T
        return z / self.scale


def initialize_head(head, features, y, weights):
    x = features.numpy().astype(float)
    targets = np.eye(head.out_features)[y]
    init = np.zeros((x.shape[1] + 1, head.out_features))
    init[-1] = np.log(np.bincount(y, weights=weights))

    def objective(flat):
        coef = flat.reshape(init.shape)
        logits = x @ coef[:-1] + coef[-1]
        penalty = .0014
        ce = np.dot(weights, logsumexp(logits, axis=1) - logits[np.arange(len(y)), y])
        dz = (softmax(logits, axis=1) - targets) * weights[:, None]
        grad = np.vstack([x.T @ dz + penalty * coef[:-1], dz.sum(0)])
        return ce + .5 * penalty * np.sum(coef[:-1] ** 2), grad.ravel()

    sol = minimize(objective, init.ravel(), method="L-BFGS-B", jac=True,
                   options=dict(maxiter=150, ftol=2e-9, gtol=4e-6))
    if not sol.success and np.abs(sol.jac).max() > 1e-4:
        raise RuntimeError(sol.message)
    coef = torch.tensor(sol.x.reshape(init.shape), dtype=head.weight.dtype)
    with torch.no_grad():
        head.weight.copy_(coef[:-1].T)
        head.bias.copy_(coef[-1])


class Fusion(nn.Module):
    def __init__(self, params, base):
        super().__init__()
        self.project = nn.ModuleDict({k: Projection(v) for k, v in params.items()})
        shared = sum(self.project[k].width for k in SHARED)
        signal = sum(self.project[k].width for k in SIGNAL)
        image = self.project["pulse"].width
        self.echo_block = base.layer4[-1]
        self.echo_concepts = base.output.requires_grad_(False)
        self.adapter = nn.Sequential(nn.Linear(4096, 8, bias=False), nn.Linear(8, 1024, bias=False))
        self.signal_head = nn.Linear(shared + signal, len(CLASSES))
        self.image_head = nn.Linear(shared + image, len(CLASSES))
        self.signal_cross, self.image_cross = nn.Linear(signal, 12, bias=False), nn.Linear(image, 12, bias=False)
        self.interaction = nn.Linear(12, len(CLASSES), bias=False)
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.interaction.weight)

    def warm_start(self, records, y, weights):
        for head, extra in [(self.signal_head, SIGNAL), (self.image_head, IMAGE)]:
            keys = SHARED + extra
            x = torch.cat([self.project[k](records[k]) for k in keys], dim=1) / math.sqrt(len(keys))
            initialize_head(head, x, y, weights)

    def forward(self, record, drop_branch=False):
        common = torch.cat([self.project[k](record[k]) for k in SHARED], dim=1)
        h = self.echo_block(record["prefix"])
        pooled = torch.cat([h.mean(2), h.amax(2)], dim=1)
        concept = self.echo_concepts(torch.cat([pooled, pooled.new_zeros(len(h), 7)], dim=1)).sigmoid()
        echo = torch.cat([self.project["echo"](pooled), self.project["concepts"](concept)], dim=1)
        image = self.project["pulse"](record["pulse"] + self.adapter(record["adapter_input"]))
        ez = self.signal_head(torch.cat([common, echo], dim=1) / math.sqrt(6))
        pz = self.image_head(torch.cat([common, image], dim=1) / math.sqrt(5))
        interaction = self.interaction(torch.tanh(3 * self.signal_cross(echo)) * torch.tanh(3 * self.image_cross(image)))
        z = .65 * ez + .35 * pz + interaction
        if drop_branch:
            u = torch.rand(len(h), 1, device=h.device)
            z = torch.where(u < .08, ez, torch.where(u > .92, pz, z))
        return z, ez, pz


def within_site_ranking(z, y, site):
    # Each eligible pair compares a label2 record with a label1 record from the same site.
    score = z[:, 1] - z[:, 0]
    pairs = (y[:, None] == 1) & (y[None, :] == 0) & (site[:, None] == site[None, :])
    losses = F.softplus(score[None, :] - score[:, None])
    return losses[pairs].sum() / pairs.sum().clamp_min(1)


def train(args):
    with args.manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = [r["record_id"] for r in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("The training manifest must contain unique record IDs.")
    y, sites, weights = source_groups(rows)
    data = read_features(args.features, ids)
    params = {k: fit_projection(data[k], k) for k in BLOCKS}
    torch.manual_seed(754)
    rng = np.random.default_rng(754)
    net = Fusion(params, load_echo(args.weights)).eval()
    net.warm_start(data, y, weights)
    net.to(args.device)
    slow = list(net.echo_block.parameters())
    adapter = list(net.adapter.parameters())
    special = {id(p) for p in slow + adapter}
    heads = [p for p in net.parameters() if p.requires_grad and id(p) not in special]
    opt = torch.optim.AdamW([dict(params=heads, lr=.0014), dict(params=slow, lr=.000025),
                             dict(params=adapter, lr=.00014)], weight_decay=.008)
    epochs, batch = 8, 96
    steps = math.ceil(len(ids) / batch)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)
    for _ in range(epochs):
        for idx in rng.choice(len(ids), size=(steps, batch), p=weights):
            record = {k: v[idx].to(args.device) for k, v in data.items()}
            labels = torch.as_tensor(y[idx], device=args.device)
            site = torch.as_tensor(sites[idx], device=args.device)
            z, ez, pz = net(record, drop_branch=True)
            aux = (F.cross_entropy(ez, labels) + F.cross_entropy(pz, labels)) / 2
            loss = .61 * F.cross_entropy(z, labels) + .22 * within_site_ranking(z, labels, site) + .17 * aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.)
            opt.step()
            schedule.step()
    if not torch.isfinite(loss):
        raise ValueError("Training produced a nonfinite loss.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(projections=params, model=net.cpu().state_dict(), classes=list(CLASSES)), args.out)
    print(f"Saved the binary classifier to {args.out}.")


@torch.inference_mode()
def predict(args):
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if tuple(saved["classes"]) != CLASSES:
        raise ValueError("Unexpected checkpoint class order.")
    model = Fusion(saved["projections"], load_echo(args.weights)).eval()
    model.load_state_dict(saved["model"])
    model.to(args.device)
    ids = sorted(f.stem for f in args.features.glob("*.npz"))
    if not ids:
        raise ValueError("No encoded ECG files found.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        out = csv.writer(stream)
        out.writerow(["record_id", *CLASSES])
        for i in range(0, len(ids), 32):
            subset = ids[i:i + 32]
            data = read_features(args.features, subset)
            z, _, _ = model({k: v.to(args.device) for k, v in data.items()})
            for rid, probs in zip(subset, z.softmax(1).cpu().tolist()):
                out.writerow([rid, *probs])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    fit_cmd, predict_cmd = sub.add_parser("fit"), sub.add_parser("predict")
    for cmd in (fit_cmd, predict_cmd):
        cmd.add_argument("--features", type=Path, required=True)
        cmd.add_argument("--weights", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--device", default="cpu")
    fit_cmd.add_argument("--manifest", type=Path, required=True)
    predict_cmd.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    (train if args.mode == "fit" else predict)(args)
