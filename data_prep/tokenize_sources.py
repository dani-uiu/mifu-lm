"""Tokeniza cada fuente limpia a un binario uint16 para entrenar con memmap (plan, sección 4.3.8).

Salida por tokenizer (4k o 16k) y fuente:
  LM_DATA/tok<N>/<fuente>/tokens.bin   documentos barajados (semilla fija), cada uno seguido de <|fin|> (id 0)
  LM_DATA/tok<N>/<fuente>/meta.json    tokens, documentos, caracteres, bytes UTF-8, semilla y orden de archivos
  LM_DATA/tok<N>/val/<fuente>.bin, <fuente>_doc_tokens.npy, <fuente>_doc_bytes.npy
                                       validación, con tokens y bytes por documento para bits por byte

Barajado: se baraja el orden de los archivos y los documentos dentro de cada archivo.
El cargador de entrenamiento además toma secuencias en posiciones aleatorias.

Uso:
  python data_prep/tokenize_sources.py --tok 4k --sources stories,wiki,web --max-tokens web=700e6
  python data_prep/tokenize_sources.py --tok 16k
"""
import argparse
import gzip
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLEAN, DATA_ROOT, VAL  # noqa: E402

REPO_TOK = Path(__file__).resolve().parents[1] / "tokenizer"
FIN = 0
SEED = 777
BATCH = 2000


def load_tok(name: str) -> Tokenizer:
    return Tokenizer.from_str(gzip.decompress((REPO_TOK / f"tokenizer-{name}.json.gz").read_bytes()).decode())


def tokenize_source(tok: Tokenizer, out_root: Path, src: str, max_tokens: float | None) -> dict:
    out = out_root / src
    out.mkdir(parents=True, exist_ok=True)
    meta_p = out / "meta.json"
    if meta_p.exists():
        print(f"ya tokenizado: {src}", flush=True)
        return json.loads(meta_p.read_text())
    files = sorted((CLEAN / src).glob("*.parquet"))
    rng = random.Random(SEED)
    rng.shuffle(files)
    tmp = out / "tokens.bin.tmp"
    n_tok = n_docs = n_chars = n_bytes = 0
    t0 = time.time()
    with open(tmp, "wb") as fh:
        for fi, f in enumerate(files):
            texts = pq.read_table(f, columns=["text"]).column("text").to_pylist()
            random.Random(SEED + fi).shuffle(texts)
            for b in range(0, len(texts), BATCH):
                chunk = texts[b : b + BATCH]
                enc = tok.encode_batch(chunk, add_special_tokens=False)
                arr = np.fromiter((i for e in enc for i in (*e.ids, FIN)), dtype=np.uint16)
                arr.tofile(fh)
                n_tok += len(arr)
                n_docs += len(chunk)
                n_chars += sum(map(len, chunk))
                n_bytes += sum(len(t.encode("utf-8")) for t in chunk)
                if max_tokens and n_tok >= max_tokens:
                    break
            print(f"  {src} [{fi+1}/{len(files)}] {n_tok/1e6:.0f}M tokens {n_docs:,} docs "
                  f"{n_tok/max(time.time()-t0,1e-9)/1e6:.2f}M tok/s", flush=True)
            if max_tokens and n_tok >= max_tokens:
                break
    os.replace(tmp, out / "tokens.bin")
    meta = {"source": src, "tokens": n_tok, "docs": n_docs, "chars": n_chars, "bytes": n_bytes,
            "chars_per_token": n_chars / max(n_tok, 1), "seed": SEED, "max_tokens": max_tokens,
            "files_used": [f.name for f in files[: fi + 1]], "dtype": "uint16", "fin_id": FIN}
    meta_p.write_text(json.dumps(meta, indent=1))
    print(f"{src}: {n_tok:,} tokens, {n_docs:,} docs, {meta['chars_per_token']:.3f} caracteres/token", flush=True)
    return meta


def tokenize_val(tok: Tokenizer, out_root: Path) -> None:
    d = out_root / "val"
    d.mkdir(parents=True, exist_ok=True)
    for f in sorted(VAL.glob("*.parquet")):
        texts = pq.read_table(f, columns=["text"]).column("text").to_pylist()
        enc = tok.encode_batch(texts, add_special_tokens=False)
        np.fromiter((i for e in enc for i in (*e.ids, FIN)), dtype=np.uint16).tofile(d / f"{f.stem}.bin")
        np.save(d / f"{f.stem}_doc_tokens.npy", np.array([len(e.ids) + 1 for e in enc], dtype=np.int64))
        np.save(d / f"{f.stem}_doc_bytes.npy", np.array([len(t.encode("utf-8")) for t in texts], dtype=np.int64))
        print(f"val {f.stem}: {len(texts)} docs, {sum(len(e.ids) for e in enc):,} tokens", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", choices=["4k", "16k"], required=True)
    ap.add_argument("--sources", default="stories,wiki,web,books")
    ap.add_argument("--max-tokens", default="", help="límites por fuente, p. ej. web=700e6")
    a = ap.parse_args()
    limits = {k: float(v) for k, v in (kv.split("=") for kv in a.max_tokens.split(",") if kv)}
    tok = load_tok(a.tok)
    out_root = DATA_ROOT / f"tok{a.tok}"
    tokenize_val(tok, out_root)
    summary = {s: tokenize_source(tok, out_root, s, limits.get(s)) for s in a.sources.split(",")}
    sp = out_root / "summary.json"
    old = json.loads(sp.read_text()) if sp.exists() else {}
    old.update({s: {k: m[k] for k in ("tokens", "docs", "chars", "bytes", "chars_per_token")}
                for s, m in summary.items()})
    sp.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
