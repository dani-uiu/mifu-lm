"""Descarga y limpia los cuentos: TinyStories en español (columna text_es), tiny-coop-es y,
opcionalmente, multilingual_tinystories (parte en español).

Salida: LM_DATA/raw/stories/staged/<subfuente>/<archivo>-NNNNN.parquet con columnas (id, text).
Reanudable: cada archivo de entrada procesado deja un marcador .done.

Uso:
    python data_prep/download_stories.py              # TinyStories + tiny-coop-es
    python data_prep/download_stories.py --mts        # además multilingual_tinystories
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MIN_CHARS, RAW, ParquetSink, basic_clean, remote_row_groups, spanish_ratio  # noqa: E402

OUT = RAW / "stories" / "staged"
TS_REPO = "datasets/igorshilov/tinystories_spanish/data/"
TS_FILES = [f"train-{i:05d}-of-00008.parquet" for i in range(8)] + ["validation-00000-of-00001.parquet"]


def keep(text: str) -> str | None:
    text = basic_clean(text or "")
    if len(text) < MIN_CHARS or spanish_ratio(text) < 0.15:
        return None
    return text


def unit(sub: str, name: str):
    """Devuelve (sink, marcador) para un archivo de entrada, o None si ya está hecho."""
    d = OUT / sub
    d.mkdir(parents=True, exist_ok=True)
    stem = Path(name).stem
    done = d / f"{stem}.done"
    if done.exists():
        print(f"ya hecho: {sub}/{name}")
        return None
    for old in d.glob(f"{stem}-*.parquet"):  # restos de una corrida interrumpida
        old.unlink()
    return ParquetSink(d, prefix=stem), done


def finish(sink: ParquetSink, done: Path, seen: int) -> None:
    sink.close()
    done.write_text(json.dumps({"seen": seen, "kept": sink.rows, "chars": sink.chars}))
    print(f"  listo {done.stem}: vistos {seen:,} guardados {sink.rows:,} chars {sink.chars/1e6:.1f}M", flush=True)


def tinystories() -> None:
    for name in TS_FILES:
        u = unit("tinystories", name)
        if not u:
            continue
        sink, done = u
        seen = 0
        for rg, tb in remote_row_groups(TS_REPO + name, ["text_es"]):
            for i, t in enumerate(tb.column("text_es").to_pylist()):
                seen += 1
                t = keep(t)
                if t:
                    sink.add(f"ts-{Path(name).stem}-{rg}-{i}", t)
        finish(sink, done, seen)


def coop() -> None:
    from huggingface_hub import hf_hub_download

    u = unit("coop", "stories_mistral.jsonl")
    if not u:
        return
    sink, done = u
    p = hf_hub_download("hetline/tiny-coop-es", "stories_mistral.jsonl", repo_type="dataset",
                        local_dir=RAW / "stories" / "hf" / "tiny-coop-es")
    seen = 0
    with open(p, encoding="utf-8") as f:
        for line in f:
            seen += 1
            row = json.loads(line)
            t = keep(row.get("text"))
            if t:
                sink.add(f"coop-{row.get('id', seen)}", t)
    finish(sink, done, seen)


def mts() -> None:
    """multilingual_tinystories: 54 JSON (listas de objetos con 'story'). Se bajan completos
    porque JSON no permite leer solo una columna; se borra cada JSON tras procesarlo."""
    from huggingface_hub import hf_hub_download

    for i in range(54):
        name = f"stories_{i:02d}.json"
        u = unit("mts", name)
        if not u:
            continue
        sink, done = u
        p = Path(hf_hub_download("robrenaud/multilingual_tinystories", name, repo_type="dataset",
                                 local_dir=RAW / "stories" / "hf" / "mts"))
        rows = json.loads(p.read_text(encoding="utf-8"))
        seen = 0
        for j, row in enumerate(rows):
            seen += 1
            t = keep(row.get("story"))
            if t:
                sink.add(f"mts-{i:02d}-{j}", t)
        finish(sink, done, seen)
        p.unlink()  # el texto útil ya quedó en parquet


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mts", action="store_true", help="incluir multilingual_tinystories (~7.8 GB)")
    ap.add_argument("--only-mts", action="store_true")
    a = ap.parse_args()
    if not a.only_mts:
        tinystories()
        coop()
    if a.mts or a.only_mts:
        mts()
