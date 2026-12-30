"""One epoch of LoRA training on a share of the training split."""

import argparse
import json
import random
import time
import zipfile
from pathlib import Path

import torch
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    prepare_model_for_kbit_training,
    set_peft_model_state_dict,
)

from rsvqa.dataset import DATA, load_split, verify
from rsvqa.model import MODEL, REVISION, encode, load, read_image

SEED = 0
CHECKPOINT_EVERY = 500


def main() -> None:
    """Train and save the adapter to ``runs/<name>``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--share", type=float, required=True, help="Share of the training split.")
    args = parser.parse_args()

    verify(DATA, ["Images_LR.zip", "LR_split_train_questions.json", "LR_split_train_answers.json"])
    train = load_split(DATA, "train")
    examples = random.Random(SEED).sample(train, round(len(train) * args.share))
    torch.manual_seed(SEED)
    processor, model = load()
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    targets = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)"
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=targets))
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

    output = Path("runs", args.name)
    checkpoint = output / "checkpoint.pt"
    done, seconds = 0, 0.0
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True)
        if state["share"] != args.share:
            raise ValueError(f"checkpoint in {output} was made with share {state['share']}")
        set_peft_model_state_dict(model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        done, seconds = state["step"], state["seconds"]
        print(f"resuming after step {done}", flush=True)

    start = time.perf_counter() - seconds
    losses: list[float] = []
    with zipfile.ZipFile(DATA / "Images_LR.zip") as archive:
        for step, example in enumerate(examples[done:], start=done + 1):
            image = read_image(archive, example.image_id)
            inputs = encode(processor, image, example, with_answer=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**inputs).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            losses.append(loss.item())
            if step % CHECKPOINT_EVERY == 0:
                mean = sum(losses) / len(losses)
                losses.clear()
                print(f"step {step}/{len(examples)} loss {mean:.3f}", flush=True)
                output.mkdir(parents=True, exist_ok=True)
                partial = checkpoint.with_suffix(".tmp")
                torch.save(
                    {
                        "share": args.share,
                        "step": step,
                        "seconds": time.perf_counter() - start,
                        "adapter": get_peft_model_state_dict(model),
                        "optimizer": optimizer.state_dict(),
                    },
                    partial,
                )
                partial.replace(checkpoint)

    model.save_pretrained(output)
    run = {
        "model": MODEL,
        "revision": REVISION,
        "share": args.share,
        "steps": len(examples),
        "seed": SEED,
        "minutes": round((time.perf_counter() - start) / 60, 1),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
    }
    (output / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    checkpoint.unlink(missing_ok=True)
    print(json.dumps(run))


if __name__ == "__main__":
    main()
