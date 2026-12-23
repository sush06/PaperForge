"""Single-GPU development recipe. No GPU libraries imported during preflight."""
import argparse
import json
import random
import time
import sys
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from .cli import read
from .inference import QWEN_ID
from .study import audit, examples, verify_pixels
from .recovery import restore, snapshot, timing


def mask_labels(full, prompt):
    if not prompt or len(full) <= len(prompt) or full[:len(prompt)] != prompt:
        raise ValueError("Chat template changed or missing answer")
    return [-100] * len(prompt) + full[len(prompt):]


def encode(processor, row, folder):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": str(folder / row["image"])},
        {"type": "text", "text": row["prompt"]}]}]
    kwargs = dict(tokenize=True, return_dict=True, return_tensors="pt")
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, **kwargs)
    messages.append({"role": "assistant", "content": [{"type": "text", "text": row["answer"]}]})
    full = processor.apply_chat_template(messages, add_generation_prompt=False, **kwargs)
    ids = full["input_ids"]
    labels = mask_labels(ids[0].tolist(), prompt["input_ids"][0].tolist())
    full["labels"] = ids.new_tensor([labels])
    return full


def preflight(root, experiment, pixels=True):
    if experiment in ("E4", "E5"):
        from .ablations import check
        return check(root, experiment, pixels)
    folder = root / "train"
    train = read(folder / "manifest.jsonl")
    validation = read(root / "validation" / "manifest.jsonl")
    audit(train, validation)
    n = {"E1": 500, "E2": 500, "E3": 2000}[experiment]
    rows = read(folder / (experiment + ".jsonl"))
    if len(rows) != n or rows != list(examples(train, experiment != "E1", n)):
        raise ValueError("Training examples differ from audited manifest")
    if pixels:
        selected = {r["id"] for r in rows}
        verify_pixels(folder, [r for r in train if r["id"] in selected])
        verify_pixels(root / "validation", validation)
    return rows


def train(root, rows, cfg, out, mode, resume=False, stop_after=None):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for QLoRA")
    set_seed(cfg["seed"])
    if resume:
        if not (out / "resume.pt").is_file():
            raise ValueError("No complete resume.pt in output directory")
    else:
        out.mkdir(parents=True, exist_ok=False)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    processor = AutoProcessor.from_pretrained(QWEN_ID, revision=cfg["revision"])
    base = AutoModelForImageTextToText.from_pretrained(
        QWEN_ID, revision=cfg["revision"], quantization_config=quant,
        dtype=torch.float16, device_map={"": 0})
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, gradient_checkpointing_kwargs={"use_reentrant": False})
    # Explicitly target decoder attention, leaving the vision tower frozen.
    targets = [name for name, module in base.named_modules()
               if ".language_model." in name and name.endswith((".self_attn.q_proj", ".self_attn.v_proj"))]
    if not targets:
        raise RuntimeError("No matching decoder projections")
    model = get_peft_model(base, LoraConfig(r=cfg["rank"], lora_alpha=cfg["alpha"],
                           lora_dropout=cfg["dropout"], target_modules=targets, bias="none"))
    model.train()
    named = {k:p for k,p in model.named_parameters() if p.requires_grad}
    params = list(named.values())
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", init_scale=256)
    accumulation = cfg["accumulation"]
    schedule = []
    rng = random.Random(cfg["seed"])
    for _ in range(cfg["epochs"]):
        schedule.extend(rng.sample(rows, len(rows)))
    if mode in ("smoke", "pilot"):
        schedule = schedule[:accumulation * (1 if mode == "smoke" else 10)]
    steps = (len(schedule) + accumulation - 1) // accumulation
    code = sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        code.update(path.read_text(encoding="utf-8").encode())
    info = dict(config=cfg, model=QWEN_ID, mode=mode, gpu=torch.cuda.get_device_name(),
                steps=steps, source_sha256=code.hexdigest(), python=sys.version.split()[0],
                schedule_sha256=sha256(json.dumps([r["id"] for r in schedule]).encode()).hexdigest(),
                cuda=torch.version.cuda, trainable=sum(p.numel() for p in params),
                versions={k:version(k) for k in ("torch","transformers","peft","bitsandbytes","accelerate","numpy","pillow")},
                examples_sha256=sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())
    if resume:
        history = restore(out, info, named, optimizer, scaler)
    else:
        history = []
        (out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if stop_after is not None and not len(history) < stop_after <= steps:
        raise ValueError("--stop-after must be an absolute upcoming step")
    print(f"Completed {len(history)}/{steps} optimizer steps", flush=True)
    with (out / "loss.jsonl").open("a", encoding="utf-8") as log:
        for step in range(len(history)+1, steps+1):
            start = (step-1)*accumulation
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            group = schedule[start:start+accumulation]
            optimizer.zero_grad(set_to_none=True)
            total = 0.0
            for row in group:
                batch = encode(processor, row, root / "train").to("cuda")
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = model(**batch).loss / len(group)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                scaler.scale(loss).backward()
                total += loss.detach().item()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            if norm.item() == 0:
                raise RuntimeError("No adapter gradient")
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            row = dict(step=step, loss=total, grad_norm=norm.item(),
                       peak_bytes=torch.cuda.max_memory_allocated(),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                       **timing(history, elapsed, steps, len(group)))
            history.append(row)
            print(json.dumps(row), file=log, flush=True)
            print(json.dumps(row), flush=True)
            if step == 1 or step % cfg["checkpoint_every"] == 0 or step in (stop_after, steps):
                snapshot(out, info, history, named, optimizer, scaler)
                print(f"Checkpoint complete at step {step}", flush=True)
            if step == stop_after and step < steps:
                return
    model.save_pretrained(out / "adapter")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("experiment", choices=["E1", "E2", "E3", "E4", "E5"])
    parser.add_argument("--config", type=Path, default=Path("configs/qlora.json"))
    parser.add_argument("--mode", choices=["check", "smoke", "pilot", "full"], default="check")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, help="checkpoint and pause at this absolute step")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "check" and (args.resume or args.stop_after is not None):
        parser.error("Select a training mode for recovery or pausing")
    rows = preflight(args.root, args.experiment)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    cfg["experiment"] = args.experiment
    print(f"{args.experiment}: {len(rows)} audited examples")
    if args.mode != "check":
        if not args.out:
            parser.error("--out required for training")
        train(args.root, rows, cfg, args.out, args.mode, args.resume, args.stop_after)


if __name__ == "__main__":
    main()
