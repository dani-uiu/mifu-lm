"""Descarga la web filtrada: FineWeb2-HQ, subconjunto spa_Latn, leyendo SOLO text, id y quality_score
(la columna embeddings ocupa ~3/4 de cada archivo y no se baja).

Cómo se eligen los documentos de mayor calidad:
  - quality_score no viene ordenado: cada row group de cada archivo mezcla todo el rango, así que no
    se puede bajar "solo lo mejor" sin bajar también el texto del resto.
  - Se estima el umbral con la columna quality_score de una muestra de archivos (barata) y se fija en
    el cuantil (1 - keep_frac). Luego se procesan archivos completos en orden fijo y se guardan solo
    los documentos con quality_score >= umbral, hasta juntar --target-chars.
  - keep_frac más bajo = más calidad pero más descarga (texto bajado ~ target / keep_frac).

Salida: LM_DATA/raw/web/staged/<archivo>-NNNNN.parquet con (id, text). Reanudable por archivo.
"""
import argparse
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (MIN_CHARS, RAW, ParquetSink, basic_clean, remote_row_groups,  # noqa: E402
                    spanish_ratio, strip_boilerplate)

REPO = "datasets/epfml/FineWeb2-HQ/spa_Latn/"
N_FILES = 504
OUT = RAW / "web" / "staged"
META = RAW / "web" / "selection.json"


def file_names(seed: int) -> list[str]:
    names = [f"000_{i:05d}.parquet" for i in range(N_FILES)]
    random.Random(seed).shuffle(names)  # orden fijo y registrado; los archivos son homogéneos
    return names


def _scores(name: str) -> np.ndarray:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    with HfFileSystem().open(REPO + name, "rb", block_size=1 << 20, cache_type="none") as f:
        # pre_buffer agrupa las lecturas por rango de todos los row groups en pocas peticiones
        return pq.ParquetFile(f, pre_buffer=True).read(columns=["quality_score"]).column(0).to_numpy()


def estimate_threshold(names: list[str], keep_frac: float, n_sample: int) -> float:
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(8) as ex:
        s = np.concatenate(list(ex.map(_scores, names[:n_sample])))
    q = float(np.quantile(s, 1 - keep_frac))
    print(f"umbral con {len(s):,} puntajes de {n_sample} archivos: q >= {q:.4f} (conserva {keep_frac:.0%})", flush=True)
    return q


def process_file(args) -> tuple[str, int, int]:
    name, thr = args
    stem = Path(name).stem
    done = OUT / f"{stem}.done"
    if done.exists():
        d = json.loads(done.read_text())
        return name, d["kept"], d["chars"]
    for old in OUT.glob(f"{stem}-*.parquet"):
        old.unlink()
    sink = ParquetSink(OUT, prefix=stem)
    seen = 0
    for _, tb in remote_row_groups(REPO + name, ["text", "id", "quality_score"]):
        q = tb.column("quality_score").to_numpy()
        texts = tb.column("text").to_pylist()
        ids = tb.column("id").to_pylist()
        for i in np.nonzero(q >= thr)[0]:
            seen += 1
            t = strip_boilerplate(basic_clean(texts[i] or ""))
            if len(t) >= MIN_CHARS and spanish_ratio(t) >= 0.10:
                sink.add(f"web-{ids[i]}", t)
    sink.close()
    done.write_text(json.dumps({"selected": seen, "kept": sink.rows, "chars": sink.chars}))
    return name, sink.rows, sink.chars


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-chars", type=float, default=13.4e9,
                    help="caracteres a juntar (~3,100M tokens x 4.32 caracteres/token)")
    ap.add_argument("--keep-frac", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--sample-files", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    names = file_names(a.seed)

    if META.exists():
        meta = json.loads(META.read_text())
        thr = meta["threshold"]
        print(f"umbral registrado: {thr:.4f} (keep_frac {meta['keep_frac']})")
    else:
        thr = estimate_threshold(names, a.keep_frac, a.sample_files)
        META.write_text(json.dumps({"threshold": thr, "keep_frac": a.keep_frac, "seed": a.seed,
                                    "sample_files": a.sample_files, "order": names}, indent=1))

    total_chars, total_docs, t0 = 0, 0, time.time()
    with Pool(a.workers) as pool:
        for k, (name, kept, chars) in enumerate(pool.imap(process_file, [(n, thr) for n in names])):
            total_chars += chars
            total_docs += kept
            el = time.time() - t0
            print(f"[{k+1}/{len(names)}] {name}: {kept:,} docs {chars/1e6:.0f}M chars | total "
                  f"{total_docs:,} docs {total_chars/1e9:.2f}G chars ({total_chars/a.target_chars:.1%}) "
                  f"{el/3600:.2f} h", flush=True)
            if total_chars >= a.target_chars:
                print("meta de caracteres alcanzada", flush=True)
                pool.terminate()
                break


if __name__ == "__main__":
    main()
