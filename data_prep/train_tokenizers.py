"""Entrena los dos tokenizers BPE byte-level (plan, sección 4.3.7).

  tokenizer-16k: 16,384 tokens, ~200M caracteres en las proporciones estables de Tiki
                 (web 55%, wiki 25%, cuentos 15%, libros 5%). Lo comparten Mifu y Tiki.
  tokenizer-4k:   4,096 tokens, ~100M caracteres en las proporciones estables de Dami
                 (web 20%, wiki 30%, cuentos 50%).

Ambos con <|fin|> (fin de documento, id 0) y <|unk|> (id 1), y el alfabeto byte-level completo.
Se guardan como JSON compacto comprimido con gzip (nivel 9) en <repo>/tokenizer/ y se reportan
bytes y caracteres por token medidos sobre la validación.

Uso: python data_prep/train_tokenizers.py [--only 4k|16k]
"""
import argparse
import gzip
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLEAN, VAL  # noqa: E402

REPO_TOK = Path(__file__).resolve().parents[1] / "tokenizer"
SPECIALS = ["<|fin|>", "<|unk|>"]
CONFIGS = {
    "16k": {"vocab": 16384, "chars": 200e6, "mix": {"web": 0.55, "wiki": 0.25, "stories": 0.15, "books": 0.05}},
    "4k": {"vocab": 4096, "chars": 100e6, "mix": {"web": 0.20, "wiki": 0.30, "stories": 0.50}},
}
MAX_DOC_CHARS = 20_000  # recorta libros largos para que la muestra tenga muchos libros distintos
SEED = 4242


def sample_texts(mix: dict, total: float, seed: int):
    """Muestra documentos de clean/<fuente> al azar (semilla fija) hasta la cuota de cada fuente."""
    rng = random.Random(seed)
    for src, frac in mix.items():
        quota = total * frac
        files = sorted((CLEAN / src).glob("*.parquet"))
        rng.shuffle(files)
        got = 0
        for f in files:
            texts = pq.read_table(f, columns=["text"]).column("text").to_pylist()
            rng.shuffle(texts)
            for t in texts:
                if len(t) > MAX_DOC_CHARS:
                    start = rng.randrange(0, len(t) - MAX_DOC_CHARS)
                    t = t[start : start + MAX_DOC_CHARS]
                yield t
                got += len(t)
                if got >= quota:
                    break
            if got >= quota:
                break
        print(f"  {src}: {got/1e6:.1f}M caracteres", flush=True)


def build(name: str) -> dict:
    cfg = CONFIGS[name]
    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=cfg["vocab"], min_frequency=2, special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
    )
    print(f"tokenizer-{name}: muestreando {cfg['chars']/1e6:.0f}M caracteres", flush=True)
    tok.train_from_iterator(sample_texts(cfg["mix"], cfg["chars"], SEED), trainer=trainer)
    assert tok.get_vocab_size() == cfg["vocab"], tok.get_vocab_size()
    assert tok.token_to_id("<|fin|>") == 0 and tok.token_to_id("<|unk|>") == 1

    REPO_TOK.mkdir(parents=True, exist_ok=True)
    compact = tok.to_str(pretty=False).encode("utf-8")
    gz = gzip.compress(compact, 9)
    out = REPO_TOK / f"tokenizer-{name}.json.gz"
    out.write_bytes(gz)

    # Verificación: carga como lo hará generate.py y mide caracteres/token en validación.
    tok2 = Tokenizer.from_str(gzip.decompress(out.read_bytes()).decode())
    res = {"vocab": cfg["vocab"], "json_compact_bytes": len(compact), "json_gz_bytes": out.stat().st_size,
           "json_pretty_bytes": len(tok.to_str(pretty=True).encode("utf-8")), "chars_per_token": {}}
    for f in sorted(VAL.glob("*.parquet")):
        texts = pq.read_table(f, columns=["text"]).column("text").to_pylist()
        enc = tok2.encode_batch(texts)
        ntok = sum(len(e.ids) for e in enc)
        assert tok2.decode(enc[0].ids) == texts[0], "el tokenizer no reconstruye el texto"
        res["chars_per_token"][f.stem] = round(sum(map(len, texts)) / ntok, 3)
    print(json.dumps(res, indent=1), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(CONFIGS), default=None)
    a = ap.parse_args()
    report = {n: build(n) for n in ([a.only] if a.only else ["4k", "16k"])}
    rp = REPO_TOK / "tokenizer_report.json"
    old = json.loads(rp.read_text()) if rp.exists() else {}
    old.update(report)
    rp.write_text(json.dumps(old, indent=1))
