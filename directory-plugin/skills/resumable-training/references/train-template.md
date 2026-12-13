# Job template for PyTorch

A complete job built on the toolkit. Keep its structure and replace the parts marked REPLACE.

Write the code block below, complete and unchanged, to `train.py`.

```python
#!/usr/bin/env python3
"""
train_template.py: a PyTorch training job that survives the machine vanishing.

Copy this file, keep the structure, and replace the three parts marked
REPLACE (data, model, final outputs). It runs as it is on synthetic data in a
few seconds on a CPU, so you can try the crash test before you change anything:

    python train_template.py --out runs/demo                 # trains to the end
    python train_template.py --out runs/demo                 # skipped: already complete
    CRASH_AT=3 python train_template.py --out runs/killed    # dies before epoch 4
    python train_template.py --out runs/killed               # resumes, same result

It needs perennial.py next to this file, or on the import path.

The five ideas, as used here:
  1. whole state: weights, optimiser, schedule, best weights, patience counter,
     loss history and all random generators are in the checkpoint;
  2. atomic writes: checkpoint and outputs go through save_atomic;
  3. done marker: <out>/results.json is written last, a finished run is skipped;
  4. durable storage: --out must point at storage that outlives the machine;
  5. resume means continue: the same command continues from the last checkpoint.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))    # toolkit next to this file
from perennial import CheckpointedTrainer, save_atomic  # noqa: E402

# Crash test only: CRASH_AT=3 kills the process before epoch 4, with no clean-up.
CRASH_AT = int(os.environ.get("CRASH_AT", "0"))


def make_data(device):
    # REPLACE: load your data. This is a small synthetic regression problem.
    g = torch.Generator().manual_seed(0)            # the data must not depend on the run
    X = torch.randn(640, 16, generator=g)
    y = X @ torch.randn(16, 1, generator=g) + 0.1 * torch.randn(640, 1, generator=g)
    X, y = X.to(device), y.to(device)
    return TensorDataset(X[:512], y[:512]), TensorDataset(X[512:], y[512:])


def build_model(device):
    # REPLACE: your model.
    return nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1)).to(device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="durable folder of this run")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every-minutes", type=float, default=None,
                    help="checkpoint by the clock (large checkpoints, Google Drive); "
                         "default: after every epoch")
    args = ap.parse_args()
    out = Path(args.out)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed)                    # before the model and the loaders
    train_set, val_set = make_data(device)
    model = build_model(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = nn.MSELoss()
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=256)

    trainer = CheckpointedTrainer(
        work_dir=out, max_epochs=args.epochs,
        save_every_minutes=args.save_every_minutes,
        save_fn=torch.save,
        # weights_only=False because the checkpoint also holds the state of the
        # random generators. Only load checkpoints that this script wrote.
        load_fn=lambda fh: torch.load(fh, map_location=device, weights_only=False))

    # Everything a resume needs lives in this dict (idea 1). Plain values only.
    state = {"best_val": float("inf"), "best_epoch": 0, "bad_epochs": 0,
             "train_losses": [], "val_losses": []}

    def on_resume(state: dict) -> None:
        # A checkpoint was loaded into `state`: put it back into the live objects.
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])

    def one_epoch(epoch: int, state: dict) -> dict:
        if CRASH_AT and epoch == CRASH_AT:
            print(f"\n   b o o m: machine reclaimed before epoch {epoch + 1}\n", flush=True)
            os._exit(1)

        model.train()
        total, n = 0.0, 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total, n = total + loss.item(), n + 1
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val = sum(loss_fn(model(xb), yb).item() for xb, yb in val_loader) / len(val_loader)

        state["train_losses"].append(total / n)
        state["val_losses"].append(val)
        if val < state["best_val"]:
            state["best_val"], state["best_epoch"], state["bad_epochs"] = val, epoch + 1, 0
            state["best_model"] = {k: v.detach().cpu().clone()
                                   for k, v in model.state_dict().items()}
        else:
            state["bad_epochs"] += 1
            if state["bad_epochs"] >= args.patience:
                trainer.request_stop()              # early stopping: this epoch is the last

        # the live objects go into the state at the end of every epoch
        state["model"] = model.state_dict()
        state["optimizer"] = optimizer.state_dict()
        state["scheduler"] = scheduler.state_dict()
        return {"train_loss": total / n, "val_loss": val, "lr": scheduler.get_last_lr()[0]}

    def on_finish(state: dict) -> dict:
        # REPLACE: final outputs. This runs after the last epoch and before the
        # done marker, so these files exist whenever results.json exists.
        save_atomic(out / "best_model.pt", state["best_model"], torch.save)
        return {"best_val": state["best_val"], "best_epoch": state["best_epoch"],
                "train_losses": state["train_losses"], "val_losses": state["val_losses"]}

    results = trainer.fit(state, one_epoch, on_resume=on_resume, on_finish=on_finish)
    m = results["metrics"]
    print(f"epochs run: {results['epochs']}  stopped early: {results['stopped_early']}  "
          f"best validation loss: {m['best_val']:.6f} (epoch {m['best_epoch']})")


if __name__ == "__main__":
    main()
```
