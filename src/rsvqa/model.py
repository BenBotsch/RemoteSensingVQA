"""Loading the pinned model in 4 bit and preparing its inputs."""

import io
import zipfile
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration

from rsvqa.dataset import Example

MODEL = "Qwen/Qwen2-VL-2B-Instruct"
REVISION = "1860c46f12b7449d0f5b426a7474ab715342bc65"
IMAGE_PIXELS = 448 * 448
INSTRUCTION = "Answer with one word or one number."
# Leaves room for other processes on the same card.
MEMORY_FRACTION = 0.8


def load() -> tuple[Any, Any]:
    """Processor and 4-bit model on the first GPU."""
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
    processor = AutoProcessor.from_pretrained(
        MODEL, revision=REVISION, min_pixels=IMAGE_PIXELS, max_pixels=IMAGE_PIXELS
    )
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL,
        revision=REVISION,
        device_map={"": 0},
        dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            llm_int8_skip_modules=["visual", "lm_head"],
        ),
    )
    return processor, model


def read_image(archive: zipfile.ZipFile, image_id: int) -> Image.Image:
    """The image of a question as RGB."""
    raw = archive.read(f"Images_LR/{image_id}.tif")
    return Image.open(io.BytesIO(raw)).convert("RGB")


def encode(
    processor: Any, image: Image.Image, example: Example, *, with_answer: bool
) -> dict[str, torch.Tensor]:
    """Model inputs on the GPU; with the answer, the labels cover only the answer."""
    text = f"{example.question} {INSTRUCTION}"
    question = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}
    prompt = processor.apply_chat_template([question], tokenize=False, add_generation_prompt=True)
    inputs = dict(processor(text=[prompt], images=[image], return_tensors="pt"))
    if with_answer:
        answer = {"role": "assistant", "content": [{"type": "text", "text": example.answer}]}
        full = processor.apply_chat_template([question, answer], tokenize=False)
        prompt_length = inputs["input_ids"].shape[1]
        inputs = dict(processor(text=[full], images=[image], return_tensors="pt"))
        inputs["labels"] = inputs["input_ids"].clone()
        inputs["labels"][:, :prompt_length] = -100
    return {key: value.to("cuda") for key, value in inputs.items()}
