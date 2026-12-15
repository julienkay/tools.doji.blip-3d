"""Reference token ids of the BLIP-3D text conditioning, for QwenEncoderTokensTest in QwenEncoderTest.cs.

For each caption and text template: the input ids that blip3d's prep_text gives with the processor of
Qwen3-VL-2B-Instruct (the chat template of one user turn, generation prompt appended), and the indices of the tokens
that CondEncoder.encode keeps (not structural). Writes Tests/Editor/Resources/qwen_text_tokens.txt, one line per caption
and template: the template, the caption (escaped as in JSON), the ids and the kept indices, separated by tabs.

Needs transformers, which the tiny pipeline venv of tools.doji.diffusers has. Run from the repository root:
  ../tools.doji.diffusers/tools/tiny_pipelines/.venv/Scripts/python tools/make_qwen_tokens.py
"""
import json
import os
import sys

import torch
from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".cache", "src", "BLIP-3D"))

from blip3d.cond import prompts  # noqa: E402
from blip3d.cond.encoder import QWEN_DEFAULT  # noqa: E402

CAPTIONS = [
    "a red chair",
    "A small wooden table with four legs and a round top.",
    "a user-friendly robot assistant",
    "ein grüner Stuhl, 3D-Modell été — \U0001FA91",
    "  two  spaces\tand a tab\nand a newline",
]


def main():
    repo, revision = QWEN_DEFAULT.split("@")
    path = snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.txt", "*.jinja"])
    # The processor of Qwen3-VL needs torchvision for its video processor. Text without images uses only its tokenizer
    # and its chat template, so these stand in for it.
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    template = None
    for name in ("chat_template.jinja", "chat_template.json"):
        if os.path.exists(os.path.join(path, name)):
            text = open(os.path.join(path, name), encoding="utf-8").read()
            template = json.loads(text)["chat_template"] if name.endswith(".json") else text
            break

    class Processor:
        tokenizer = tok

        def apply_chat_template(self, messages, **kwargs):
            return tok.apply_chat_template(messages, chat_template=template, **kwargs)

        def __call__(self, text, return_tensors):
            return tok(text, return_tensors=return_tensors)

    proc = Processor()
    structural = torch.tensor(sorted(prompts.structural_token_ids(tok)), dtype=torch.long)
    lines = []
    for index in range(len(prompts.TEXT_TEMPLATES)):
        for caption in CAPTIONS:
            chat = prompts.chat_text(proc, prompts.text_prompt(caption, index))
            ids = proc(text=[chat], return_tensors="pt")["input_ids"][0]
            keep = ~torch.isin(ids, structural)
            kept = torch.nonzero(keep).flatten()
            lines.append("\t".join([str(index), json.dumps(caption)[1:-1],
                                    " ".join(map(str, ids.tolist())), " ".join(map(str, kept.tolist()))]))
            print(index, ascii(caption), len(ids), "tokens,", len(kept), "kept")
    print("structural ids:", structural.tolist())
    out = os.path.join(ROOT, "tools.doji.blip-3d", "Tests", "Editor", "Resources", "qwen_text_tokens.txt")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
