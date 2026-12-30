"""Answer the questions of a split with the base model or a trained adapter."""

import argparse
import json
import time
import zipfile
from pathlib import Path

import torch
from peft import PeftModel

from rsvqa.dataset import DATA, load_split, verify
from rsvqa.model import encode, load, read_image
from rsvqa.report import SPLITS, answered, select, write

RUNS = Path("runs")


def main() -> None:
    """Write ``results/<split>/<name>.json``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--split", choices=SPLITS, default="val")
    args = parser.parse_args()

    questions = [f"LR_split_{args.split}_{part}.json" for part in ("questions", "answers")]
    verify(DATA, ["Images_LR.zip", *questions])
    examples = select(load_split(DATA, args.split), args.split)
    processor, model = load()
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    # A run over the test split takes hours, so the answers survive an interruption.
    partial = RUNS / "answers" / args.split / f"{args.name}.jsonl"
    partial.parent.mkdir(parents=True, exist_ok=True)
    rows = answered(partial, examples)
    gpu = torch.cuda.get_device_name()
    with (
        zipfile.ZipFile(DATA / "Images_LR.zip") as archive,
        partial.open("a", encoding="utf-8", newline="\n") as file,
        torch.inference_mode(),
    ):
        for number, example in enumerate(examples[len(rows) :], start=len(rows) + 1):
            start = time.perf_counter()
            image = read_image(archive, example.image_id)
            inputs = encode(processor, image, example, with_answer=False)
            with torch.autocast("cuda", dtype=torch.float16):
                output = model.generate(**inputs, max_new_tokens=6, do_sample=False)
            new = output[0, inputs["input_ids"].shape[1] :]
            answer = processor.decode(new, skip_special_tokens=True)
            seconds = time.perf_counter() - start
            row = {"question": example.question, "answer": answer, "seconds": seconds, "gpu": gpu}
            rows.append(row)
            file.write(json.dumps(row) + "\n")
            file.flush()
            if number % 500 == 0:
                print(f"{number}/{len(examples)}", flush=True)
    gpus = " and ".join(sorted({r["gpu"] for r in rows}))
    timing = [r["seconds"] for r in rows], gpus
    write(args.name, args.split, examples, [r["answer"] for r in rows], timing)
    partial.unlink()


if __name__ == "__main__":
    main()
