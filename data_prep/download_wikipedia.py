"""Descarga y limpia Wikipedia en español (wikimedia/wikipedia, config 20231101.es).

Lee solo las columnas id, title y text. Antepone el título al artículo y corta las secciones
finales de puro listado (Referencias, Enlaces externos, Bibliografía, Véase también).

Salida: LM_DATA/raw/wiki/staged/<archivo>-NNNNN.parquet con columnas (id, text). Reanudable.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MIN_CHARS, RAW, ParquetSink, basic_clean, remote_row_groups  # noqa: E402

CONFIG = "20231101.es"
REPO = f"datasets/wikimedia/wikipedia/{CONFIG}/"
FILES = [f"train-{i:05d}-of-00013.parquet" for i in range(13)]
OUT = RAW / "wiki" / "staged"

_TAIL = re.compile(r"\n(Referencias|Notas|Enlaces externos|Bibliografía|Véase también|"
                   r"Notas y referencias|Fuentes|Lecturas adicionales)\s*\n", re.IGNORECASE)


def clean_article(title: str, text: str) -> str | None:
    text = basic_clean(text or "")
    m = _TAIL.search(text)
    if m and m.start() > len(text) * 0.3:  # solo si la sección está en la parte final
        text = text[: m.start()].rstrip()
    if len(text) < MIN_CHARS:
        return None
    title = (title or "").strip()
    if title and not text.startswith(title):
        text = f"{title}\n\n{text}"
    return text


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        stem = Path(name).stem
        done = OUT / f"{stem}.done"
        if done.exists():
            print("ya hecho:", name)
            continue
        for old in OUT.glob(f"{stem}-*.parquet"):
            old.unlink()
        sink = ParquetSink(OUT, prefix=stem)
        seen = 0
        for _, tb in remote_row_groups(REPO + name, ["id", "title", "text"]):
            for doc_id, title, text in zip(*(tb.column(c).to_pylist() for c in ("id", "title", "text"))):
                seen += 1
                t = clean_article(title, text)
                if t:
                    sink.add(f"wiki-{doc_id}", t)
        sink.close()
        done.write_text(json.dumps({"seen": seen, "kept": sink.rows, "chars": sink.chars}))
        print(f"listo {name}: vistos {seen:,} guardados {sink.rows:,} chars {sink.chars/1e6:.1f}M", flush=True)


if __name__ == "__main__":
    main()
