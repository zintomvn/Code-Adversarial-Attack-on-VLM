"""Compare CLIP layer readouts on clean images and their saved descriptions."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


def readouts(states, positions, norm, project):
    depth = len(states) - 1  # hidden_states[0] precedes transformer block 1
    if depth < 4:
        raise ValueError("At least four transformer blocks are required")
    rows = torch.arange(len(positions), device=positions.device)
    middle = (depth + 1) // 2
    raw = {i: states[i][rows, positions] for i in {middle, depth - 1, depth}}

    def head(x):
        return F.normalize(project(norm(x)).float(), dim=-1)

    unit = {i: head(x) for i, x in raw.items()}
    return {
        "last": unit[depth],
        "late_2": F.normalize(unit[depth - 1] + unit[depth], dim=-1),
        "middle_last": F.normalize(unit[middle] + unit[depth], dim=-1),
        "middle_last_pre_head": head((raw[middle] + raw[depth]) / 2),
    }


@torch.inference_mode()
def measure(model, processor, records, root, device):
    images, captions = {}, {}
    for record in records:
        with Image.open(root / record["image"]) as image:
            pixels = processor(images=image.convert("RGB"), return_tensors="pt").pixel_values
        vision = model.vision_model(pixel_values=pixels.to(device), output_hidden_states=True)
        texts = processor.tokenizer(record["caption"], return_tensors="pt", padding=True,
                                   truncation=True, max_length=model.config.text_config.max_position_embeddings).to(device)
        text = model.text_model(**texts, output_hidden_states=True)
        eos = texts.input_ids.eq(processor.tokenizer.eos_token_id) & texts.attention_mask.bool()
        if not eos.any(dim=1).all():
            raise ValueError(f'Missing EOT for {record["image"]}')
        image_arms = readouts(vision.hidden_states, torch.zeros(1, device=device, dtype=torch.long),
                              model.vision_model.post_layernorm, model.visual_projection)
        text_arms = readouts(text.hidden_states, eos.long().argmax(dim=1),
                             model.text_model.final_layer_norm, model.text_projection)
        for arms, native, cache in (
            (image_arms, model.visual_projection(vision.pooler_output), images),
            (text_arms, model.text_projection(text.pooler_output), captions),
        ):
            torch.testing.assert_close(arms["last"], F.normalize(native.float(), dim=-1))
            for mode, vectors in arms.items():
                cache.setdefault(mode, []).append(vectors.cpu())

    results = []
    for image_mode, gallery in images.items():
        gallery = torch.cat(gallery)
        for text_mode, groups in captions.items():
            rows = []
            for i, group in enumerate(groups):
                scores = group @ gallery.T
                # A tie is a failure. Each caption competes against every other image.
                correct = scores[:, i]
                alternatives = torch.cat((scores[:, :i], scores[:, i + 1:]), dim=1)
                margin = correct - alternatives.max(dim=1).values
                rows.append(dict(image=records[i]["image"], captions=len(group),
                                 mean_top1=(margin > 0).float().mean().item(),
                                 worst_margin=margin.min().item()))
            results.append(dict(image_mode=image_mode, text_mode=text_mode, rows=rows,
                                macro_top1=sum(r["mean_top1"] for r in rows) / len(rows),
                                all_captions_top1=sum(r["worst_margin"] > 0 for r in rows) / len(rows)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_root", type=Path)
    parser.add_argument("caption_json", type=Path)
    parser.add_argument("--model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--revision")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = json.loads(args.caption_json.read_text(encoding="utf-8"))
    if args.limit is not None:
        if args.limit < 2:
            parser.error("--limit must be at least 2")
        records = records[:args.limit]
    if len(records) < 2 or len({r["image"] for r in records}) != len(records):
        parser.error("Provide at least two distinct images and one record per image")
    for row in records:
        bank = row["caption"]
        if isinstance(bank, str):
            bank = [bank]
        if not isinstance(bank, list) or not all(isinstance(c, str) for c in bank):
            parser.error(f'Invalid captions for {row["image"]}')
        row["caption"] = list(dict.fromkeys(c.strip() for c in bank if c.strip()))
        if not row["caption"]:
            parser.error(f'Empty caption bank for {row["image"]}')
    processor = CLIPProcessor.from_pretrained(args.model, revision=args.revision)
    model = CLIPModel.from_pretrained(args.model, revision=args.revision).eval().to(args.device)
    results = measure(model, processor, records, args.image_root, args.device)
    report = dict(model=args.model, revision=getattr(model.config, "_commit_hash", None) or args.revision,
                  manifest=str(args.caption_json), results=results)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
