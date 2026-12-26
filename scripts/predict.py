"""Run every trained model of one seed on every dataset and save the predictions.

After this step, all evaluation is plain numpy on the saved predictions (no GPU, no torch).

Usage:
    python scripts/predict.py --pde burgers --model base --size small --seed 0

Writes preds/<pde>/<model>/<size>/seed<s>/<dataset>.npz with
    ens      (M, n, N)  predictions of the M deep-ensemble members
    mcd_mean (n, N)     MC-dropout predictive mean   (only for model sizes with an MC-dropout model)
    mcd_std  (n, N)     MC-dropout predictive std
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config as cfg
from src.experiment import Experiment, add_args
from src.fno import FNO1d, get_device


def load_model(path, fno, dropout, device):
    m = FNO1d(**fno, dropout=dropout).to(device)
    m.load_state_dict(torch.load(path, map_location=device))
    m.eval()
    return m


@torch.no_grad()
def predict(model, a, device, bs=500):
    return np.concatenate([model(a[i:i + bs].to(device)).cpu().numpy() for i in range(0, len(a), bs)])


@torch.no_grad()
def predict_mcd(model, a, device, n_samples, bs=500):
    model.train()  # dropout active; the model has no batch-norm, so this only affects dropout
    means, stds = [], []
    for i in range(0, len(a), bs):
        x = a[i:i + bs].to(device)
        s = torch.stack([model(x) for _ in range(n_samples)])
        means.append(s.mean(0).cpu().numpy())
        stds.append(s.std(0).cpu().numpy())
    model.eval()
    return np.concatenate(means), np.concatenate(stds)


def main():
    p = add_args(argparse.ArgumentParser())
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    exp = Experiment(args.pde, args.model, args.size)

    device = get_device(args.device)
    torch.manual_seed(12345 + args.seed)  # MC-dropout masks
    ck = exp.ckpt_dir(args.seed)
    ens = [load_model(os.path.join(ck, f"ens{m}.pt"), exp.fno, 0.0, device) for m in range(cfg.N_ENSEMBLE)]
    mcd = load_model(os.path.join(ck, "mcd.pt"), exp.fno, cfg.DROPOUT_P, device) if exp.has_mcd else None

    out_dir = exp.pred_dir(args.seed)
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(exp.data_dir, "*.npz")))
    files = [f for f in files if not os.path.basename(f).startswith(("clf_", "train"))]
    for f in files:
        a = torch.from_numpy(np.load(f)["a"])
        out = dict(ens=np.stack([predict(m, a, device) for m in ens]).astype(np.float32))
        if mcd is not None:
            mm, ms = predict_mcd(mcd, a, device, cfg.MC_SAMPLES)
            out.update(mcd_mean=mm.astype(np.float32), mcd_std=ms.astype(np.float32))
        name = os.path.basename(f)
        np.savez_compressed(os.path.join(out_dir, name), **out)
        print(f"  {exp.name} seed{args.seed} {name}", flush=True)


if __name__ == "__main__":
    main()
