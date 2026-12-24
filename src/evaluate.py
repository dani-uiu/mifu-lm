"""Compara la pérdida de validación del checkpoint bf16 y del archivo int4 exportado (plan, sección 8.3).

Degradación = pérdida mezclada del int4 cargado - pérdida del modelo bf16, sobre el mismo conjunto.
Escribe un JSON con ambas evaluaciones por fuente (nats/token y bits por byte).

Uso:
    python src\\evaluate.py --ckpt <last.pt> --int4 <archivo-int4.pt> --out results\\eval.json [--max-tokens 0]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import evaluate  # noqa: E402
from model import LM, ModelConfig  # noqa: E402
from quantize import load_exported  # noqa: E402

DATA_ROOT = Path(os.environ.get("LM_DATA", r"F:\Proyectos\lm-data"))
SOURCES = ["web", "wiki", "stories", "books"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--int4", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=0, help="0 = validación completa")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    val_root = DATA_ROOT / cfg["tok_dir"] / "val"
    ctx = cfg["model"]["context"]

    m = LM(ModelConfig(**cfg["model"]))
    m.load_state_dict(ck["model"])
    m = m.to(a.device)
    bf16 = evaluate(m, val_root, SOURCES, ctx, a.device, max_tokens=a.max_tokens)
    del m
    q, _ = load_exported(a.int4, a.device)
    int4 = evaluate(q, val_root, SOURCES, ctx, a.device, max_tokens=a.max_tokens)
    res = {"step": ck["step"], "max_tokens_per_source": a.max_tokens, "bf16": bf16, "int4": int4,
           "degradation_nats": int4["mixed"]["loss"] - bf16["mixed"]["loss"],
           "int4_bytes": Path(a.int4).stat().st_size}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for s in bf16:
        print(f"{s:8s} bf16 {bf16[s]['loss']:.4f} nats {bf16[s]['bpb']:.4f} bpb | int4 {int4[s]['loss']:.4f} nats "
              f"{int4[s]['bpb']:.4f} bpb")
    print(f"degradación mezclada: {res['degradation_nats']:+.4f} nats/token")


if __name__ == "__main__":
    main()
