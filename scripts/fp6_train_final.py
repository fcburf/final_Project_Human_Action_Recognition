import sys
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import fp3_feature_experiment as E
from fp5_mirror_experiment import mirror
from p3_train_mlp import ActionMLP, BATCH_SIZE, EPOCHS, LEARNING_RATE

CKPT_DIR = ROOT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 0


def main():
    labels, videos = E.load_videos()
    X = np.concatenate([E.f_orient(v["X"]) for v in videos] + [E.f_orient(mirror(v["X"])) for v in videos])
    y = np.concatenate([[v["label"]] * len(v["X"]) for v in videos] * 2).astype(np.int64)
    print("training windows:", X.shape, " per class:", {n: int((y == i).sum()) for n, i in labels.items()})

    torch.manual_seed(SEED)
    model = ActionMLP(input_size=X.shape[1] * X.shape[2], num_classes=len(labels))
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y)), batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    for ep in range(EPOCHS):
        model.train(); tot = cor = 0
        for xb, yb in loader:
            opt.zero_grad(); out = model(xb); loss = crit(out, yb); loss.backward(); opt.step()
            tot += len(yb); cor += (out.argmax(1) == yb).sum().item()
        if (ep + 1) % 10 == 0:
            print(f"epoch {ep + 1:02d}  train acc {cor / tot:.3f}")

    torch.save(model.state_dict(), CKPT_DIR / "final_mlp.pth")
    meta = dict(model="ActionMLP (p3_train_mlp.py)", features="orientation-normalized world keypoints (fp3.f_orient)",
                augmentation="left-right mirror (fp5.mirror)", seq_length=E.p2.SEQ_LENGTH,
                input_size=int(X.shape[1] * X.shape[2]), labels=labels, seed=SEED, epochs=EPOCHS,
                train_videos=sorted(v["vid"] for v in videos),
                cv_accuracy="0.946 +- 0.047 (6-fold video CV x 3 seeds, results/mirror_experiment)")
    json.dump(meta, open(CKPT_DIR / "final_mlp.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("saved", CKPT_DIR / "final_mlp.pth")


if __name__ == "__main__":
    main()
