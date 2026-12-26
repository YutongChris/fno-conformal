"""Train one FNO.

Usage:
    python scripts/train.py --pde burgers --model base --size small --seed 0 --member 0
    python scripts/train.py --pde kdv --model large --size full --seed 2 --member 4
    python scripts/train.py --pde burgers --model base --size small --seed 0 --mcd   # MC dropout

Each "seed" is one independent repetition of the whole experiment. Within a seed,
ensemble member m uses torch seed 1000*seed + m; the MC-dropout model uses 1000*seed + 999.
The calibration set is never touched during training (no early stopping on it).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config as cfg
from src.experiment import Experiment, add_args
from src.fno import FNO1d, relative_l2, get_device


def load(path):
    d = np.load(path)
    return torch.from_numpy(d["a"]), torch.from_numpy(d["u"])


def main():
    p = add_args(argparse.ArgumentParser())
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--member", type=int, default=0)
    p.add_argument("--mcd", action="store_true", help="train the MC-dropout model instead")
    p.add_argument("--epochs", type=int, default=None, help="override config")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    exp = Experiment(args.pde, args.model, args.size)
    if args.mcd and not exp.has_mcd:
        sys.exit(f"{exp}: MC dropout is only trained for model sizes with mcd=True in src/config.py")

    tc = dict(cfg.TRAIN[args.size])
    if args.epochs is not None:
        tc["epochs"] = args.epochs
    torch_seed = 1000 * args.seed + (999 if args.mcd else args.member)
    torch.manual_seed(torch_seed)
    np.random.seed(torch_seed)
    device = get_device(args.device)

    data_dir = exp.data_dir
    a_tr, u_tr = load(os.path.join(data_dir, "train.npz"))
    a_te, u_te = load(os.path.join(data_dir, "test.npz"))

    model = FNO1d(**exp.fno, dropout=cfg.DROPOUT_P if args.mcd else 0.0).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"])
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(a_tr, u_tr), batch_size=tc["batch_size"], shuffle=True,
        generator=torch.Generator().manual_seed(torch_seed))

    name = "mcd" if args.mcd else f"ens{args.member}"
    print(f"[{exp.name} {name} seed={args.seed}] device={device} params="
          f"{sum(p.numel() for p in model.parameters())} epochs={tc['epochs']}", flush=True)
    t0 = time.time()
    log_every = max(1, tc["epochs"] // 10)
    for ep in range(tc["epochs"]):
        model.train()
        tot, nb = 0.0, 0
        for a, u in loader:
            a, u = a.to(device), u.to(device)
            loss = relative_l2(model(a), u)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        sched.step()
        if (ep + 1) % log_every == 0 or ep == tc["epochs"] - 1:
            model.eval()
            with torch.no_grad():
                te = relative_l2(model(a_te.to(device)), u_te.to(device)).item()
            print(f"  epoch {ep + 1:4d}  train relL2 {tot / nb:.4e}  ID-test relL2 {te:.4e}  "
                  f"[{time.time() - t0:.0f}s]", flush=True)

    out_dir = exp.ckpt_dir(args.seed)
    os.makedirs(out_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out_dir, name + ".pt"))
    with open(os.path.join(out_dir, name + ".json"), "w") as f:
        json.dump(dict(pde=exp.pde, model=exp.model, fno=exp.fno,
                       train_rel_l2=tot / nb, id_test_rel_l2=te, epochs=tc["epochs"],
                       torch_seed=torch_seed, seconds=time.time() - t0), f, indent=2)


if __name__ == "__main__":
    main()
