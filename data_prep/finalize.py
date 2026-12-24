"""Paso final del texto: deduplica entre fuentes, aparta la validación y quita casi-duplicados de ella.

Entrada: LM_DATA/raw/<fuente>/staged/**/<archivo>-NNNNN.parquet (solo archivos con su marcador .done).
Salida:
  LM_DATA/clean/<fuente>/<archivo>.parquet   texto de entrenamiento (id, text)
  LM_DATA/val/<fuente>.parquet y <fuente>_ids.txt   validación (los mismos docs para los 3 modelos)
  LM_DATA/clean/stats.json   documentos, caracteres y bytes UTF-8 por fuente, y lo descartado

Reglas (plan, sección 4.3):
  - Duplicados exactos por hash del texto normalizado. Si un texto aparece en varias fuentes se queda
    en la de mayor prioridad: wiki > books > stories > web.
  - Validación por fuente: 2,000 web, 1,000 wiki, 1,000 cuentos, 50 libros, con semilla fija.
  - Casi-duplicados de validación: de cada documento de entrenamiento se toman hasta 32 shingles
    (8-gramas de palabras) repartidos por el texto; si la mitad o más aparecen en validación, se descarta.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLEAN, CLEAN_SCHEMA, RAW, VAL, shingles, text_hash  # noqa: E402

PRIORITY = ("wiki", "books", "stories", "web")
N_VAL = {"web": 2000, "wiki": 1000, "stories": 1000, "books": 50}
SEED = 20261223


def staged_files(src: str) -> list[Path]:
    """Parquet terminados de una fuente, en orden estable. Ignora restos sin marcador .done."""
    out = []
    for f in sorted((RAW / src / "staged").rglob("*.parquet")):
        stem = f.stem.rsplit("-", 1)[0]
        if (f.parent / f"{stem}.done").exists():
            out.append(f)
    return out


def hash_file(f: Path) -> np.ndarray:
    # Por lotes, para no tener el archivo completo como cadenas de Python en RAM.
    out = []
    for b in pq.ParquetFile(f).iter_batches(batch_size=5000, columns=["text"]):
        out.append(np.fromiter((text_hash(t) for t in b.column(0).to_pylist()), dtype=np.int64))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


_VAL_SH: np.ndarray | None = None


def _init(val_sh_path: str) -> None:
    global _VAL_SH
    _VAL_SH = np.load(val_sh_path)


def near_val(text: str) -> bool:
    w = text.split()
    if len(w) < 8:
        return False
    # Hasta 32 posiciones repartidas; se calculan solo esos shingles (barato en textos largos).
    pos = np.unique(np.linspace(0, len(w) - 8, num=min(32, len(w) - 7)).astype(int))
    sample = np.array([shingles(" ".join(w[p : p + 8]))[0] for p in pos], dtype=np.int64)
    idx = np.searchsorted(_VAL_SH, sample)
    idx[idx >= len(_VAL_SH)] = 0
    return (np.mean(_VAL_SH[idx] == sample)) >= 0.5


def write_file(args) -> dict:
    f, src, keep, out = args
    tb = pq.read_table(f, columns=["id", "text"])
    ids, texts = tb.column("id").to_pylist(), tb.column("text").to_pylist()
    o_ids, o_texts, near = [], [], 0
    for k, i, t in zip(keep, ids, texts):
        if not k:
            continue
        if near_val(t):
            near += 1
            continue
        o_ids.append(i)
        o_texts.append(t)
    out = Path(out)
    tmp = out.with_suffix(".tmp")
    pq.write_table(pa.table({"id": o_ids, "text": o_texts}, schema=CLEAN_SCHEMA), tmp, compression="zstd")
    tmp.replace(out)
    return {"src": src, "docs": len(o_ids), "chars": sum(map(len, o_texts)),
            "bytes": sum(len(t.encode("utf-8")) for t in o_texts), "near_val": near}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--sources", default=",".join(PRIORITY))
    a = ap.parse_args()
    sources = [s for s in PRIORITY if s in a.sources.split(",")]
    files = {s: staged_files(s) for s in sources}
    for s in sources:
        print(f"{s}: {len(files[s])} archivos", flush=True)

    # 1) hashes de todos los documentos, en orden de prioridad
    order = [(s, f) for s in sources for f in files[s]]
    with Pool(a.workers) as pool:
        hashes = pool.map(hash_file, [f for _, f in order])
    allh = np.concatenate(hashes)
    _, first = np.unique(allh, return_index=True)
    keep_all = np.zeros(len(allh), dtype=bool)
    keep_all[first] = True
    print(f"documentos {len(allh):,}; duplicados exactos {len(allh) - keep_all.sum():,}", flush=True)

    # 2) validación: muestreo con semilla entre los documentos únicos de cada fuente
    rng = np.random.default_rng(SEED)
    VAL.mkdir(parents=True, exist_ok=True)
    offs = np.cumsum([0] + [len(h) for h in hashes])
    src_of = np.concatenate([[i] * len(h) for i, h in enumerate(hashes)]) if hashes else np.array([])
    val_mask = np.zeros(len(allh), dtype=bool)
    val_sh = []
    stats = {"dedup_exact_removed": int(len(allh) - keep_all.sum()), "sources": {}}
    for s in sources:
        fi = [i for i, (ss, _) in enumerate(order) if ss == s]
        cand = np.nonzero(keep_all & np.isin(src_of, fi))[0]
        pick = np.sort(rng.choice(cand, size=min(N_VAL[s], len(cand)), replace=False))
        val_mask[pick] = True
        v_ids, v_texts = [], []
        file_of = np.searchsorted(offs, pick, side="right") - 1
        for k in np.unique(file_of):  # cada archivo se lee una sola vez
            rows = (pick[file_of == k] - offs[k]).tolist()
            tb = pq.read_table(order[k][1], columns=["id", "text"]).take(rows)
            v_ids.extend(tb.column("id").to_pylist())
            v_texts.extend(tb.column("text").to_pylist())
        pq.write_table(pa.table({"id": v_ids, "text": v_texts}, schema=CLEAN_SCHEMA), VAL / f"{s}.parquet")
        (VAL / f"{s}_ids.txt").write_text("\n".join(v_ids) + "\n", encoding="utf-8")
        for t in v_texts:
            val_sh.extend(shingles(t))
        stats["sources"][s] = {"val_docs": len(v_ids), "val_chars": sum(map(len, v_texts)),
                               "val_bytes": sum(len(t.encode("utf-8")) for t in v_texts)}
        print(f"validación {s}: {len(v_ids)} docs", flush=True)
    val_sh_path = VAL / "val_shingles.npy"
    np.save(val_sh_path, np.unique(np.array(val_sh, dtype=np.int64)))

    # 3) escribir entrenamiento sin duplicados, sin validación y sin casi-duplicados de validación
    train_keep = keep_all & ~val_mask
    tasks = []
    for k, (s, f) in enumerate(order):
        d = CLEAN / s
        d.mkdir(parents=True, exist_ok=True)
        name = f"{f.parent.name}__{f.stem}.parquet"
        tasks.append((f, s, train_keep[offs[k]:offs[k + 1]], str(d / name)))
    with Pool(a.workers, initializer=_init, initargs=(str(val_sh_path),)) as pool:
        for r in pool.imap_unordered(write_file, tasks):
            st = stats["sources"][r["src"]]
            for key in ("docs", "chars", "bytes", "near_val"):
                st[key] = st.get(key, 0) + r[key]
    (CLEAN / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
