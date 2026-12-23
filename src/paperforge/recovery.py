"""Save complete optimizer boundaries, using only tensors and primitive state."""
import json
import os
import random


def timing(history, seconds, steps, examples):
    elapsed = sum(r["seconds"] for r in history) + seconds
    done = len(history) + 1
    return dict(seconds=seconds, examples_per_s=examples / seconds,
                mean_step_s=elapsed / done, eta_s=elapsed / done * (steps - done))


def snapshot(out, info, history, params, optimizer, scaler):
    import torch
    import numpy as np

    name, keys, pos, gaussian, cached = np.random.get_state()
    state = dict(info=info, history=history, params={k:p.detach().cpu() for k,p in params.items()},
                 optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                 python=random.getstate(), numpy=(name, keys.tolist(), pos, gaussian, cached),
                 cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)
    temp = out / "resume.tmp"
    with temp.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(out / "resume.pt")


def restore(out, info, params, optimizer, scaler):
    import torch
    import numpy as np

    state = torch.load(out / "resume.pt", map_location="cpu", weights_only=True)
    if state["info"] != info or list(state["params"]) != list(params):
        raise ValueError("Checkpoint configuration, environment, data or parameter order changed")
    history = state["history"]
    if not history or any(row["step"] != i for i,row in enumerate(history, 1)):
        raise ValueError("Invalid checkpoint history")
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(state["params"][k])
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    # Discard partial lines and any work logged after the last durable update.
    temp = out / "loss.tmp"
    temp.write_text("".join(json.dumps(r) + "\n" for r in history), encoding="utf-8")
    temp.replace(out / "loss.jsonl")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
    return history
