"""Genera texto en español con un modelo exportado int4 (Dami, Mifu o Tiki 1.0).

Lee la arquitectura de los metadatos del .pt, descuantiza al cargar y funciona en GPU o CPU.
No necesita el checkpoint de entrenamiento.

Uso (PowerShell):
    python generate.py --modelo dami-1.0-7m-es-int4.pt --tokenizer tokenizer-4k.json.gz --prompt "Había una vez"
"""
import argparse
import gzip
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from quantize import load_exported  # noqa: E402

FIN = "<|fin|>"


@torch.no_grad()
def generate(model, tok, prompt: str, max_new: int, temperature: float, top_k: int, device: str) -> str:
    ids = tok.encode(prompt).ids
    fin = tok.token_to_id(FIN)
    x = torch.tensor([ids], device=device)
    ctx = model.cfg.context
    for _ in range(max_new):
        logits = model(x[:, -ctx:])[:, -1, :].float()
        if temperature <= 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(torch.softmax(logits, -1), 1)
        if nxt.item() == fin:
            break
        x = torch.cat([x, nxt], dim=1)
    return tok.decode(x[0].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--temperatura", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.manual_seed(a.semilla)
    model, blob = load_exported(a.modelo, a.device)
    tok = Tokenizer.from_str(gzip.decompress(Path(a.tokenizer).read_bytes()).decode())
    sys.stdout.reconfigure(encoding="utf-8")
    print(generate(model, tok, a.prompt, a.tokens, a.temperatura, a.top_k, a.device))


if __name__ == "__main__":
    main()
