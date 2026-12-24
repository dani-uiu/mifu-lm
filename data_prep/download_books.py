"""Descarga y limpia libros de dominio público en español.

1. Project Gutenberg en español (manu/project_gutenberg, split es): se quita el encabezado y el pie
   de licencia de Gutenberg.
2. PleIAs/Spanish-PD-Books (transcrito por OCR): se descartan los libros con mucha basura de OCR y
   se reparan cortes de línea, hasta juntar --target-chars en total (Gutenberg incluido).

En ambos se deshifenan palabras cortadas al final de línea y se unen las líneas sueltas de un
mismo párrafo (los saltos dobles se conservan).

Salida: LM_DATA/raw/books/staged/<subfuente>/<archivo>-NNNNN.parquet con (id, text). Reanudable.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW, ParquetSink, basic_clean, remote_row_groups, spanish_ratio  # noqa: E402

OUT = RAW / "books" / "staged"
GUT = "datasets/manu/project_gutenberg/data/es-00000-of-00001-ad684e007393cf76.parquet"
PD_REPO = "datasets/PleIAs/Spanish-PD-Books/"
PD_FILES = [f"spanish_pd_{i}.parquet" for i in range(1, 130)]
MIN_BOOK_CHARS = 20_000

_GUT_START = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG[^\n]*\n", re.IGNORECASE)
_GUT_END = re.compile(r"\n[^\n]*\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG|\nEnd of (the )?Project Gutenberg",
                      re.IGNORECASE)
_HYPHEN = re.compile(r"(\w)[-\u00ad]\n(\w)")
_SINGLE_NL = re.compile(r"(?<!\n)\n(?!\n)")
_OK_CHARS = re.compile(r"[\wáéíóúüñÁÉÍÓÚÜÑ\s.,;:¡!¿?()«»\"'\-—–]")
_WORDS = re.compile(r"\S+")


_SHORT_LINE = re.compile(r"(?m)^[ \t]*\S{1,2}[ \t]*$\n?")


def reflow(text: str) -> str:
    text = _SHORT_LINE.sub("", text)  # números de página y restos de OCR de 1–2 caracteres
    text = _HYPHEN.sub(r"\1\2", text)
    text = _SINGLE_NL.sub(" ", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def ocr_quality(text: str) -> dict:
    """Métricas de calidad de OCR sobre 3 trozos del libro (inicio, medio y final del cuerpo)."""
    n = len(text)
    sample = "".join(text[int(n * p): int(n * p) + 20_000] for p in (0.15, 0.5, 0.8))
    if not sample:
        return {"ok_chars": 0, "es": 0, "short_lines": 1, "junk_words": 1}
    ok = len(_OK_CHARS.findall(sample)) / len(sample)
    lines = [ln for ln in sample.split("\n") if ln.strip()]
    short = sum(len(ln.strip()) <= 2 for ln in lines) / max(len(lines), 1)
    words = _WORDS.findall(sample)
    # "Palabra basura": mezcla letras con dígitos/símbolos, o sin vocales y de más de 3 letras.
    junk = sum(
        bool(re.search(r"[a-záéíóú]", w, re.I)) and (bool(re.search(r"[0-9/\\^<>{}|$#*=~]", w))
                                                    or (len(w) > 3 and not re.search(r"[aeiouáéíóúy]", w, re.I)))
        for w in words
    ) / max(len(words), 1)
    return {"ok_chars": ok, "es": spanish_ratio(sample, max_words=3000), "short_lines": short, "junk_words": junk}


def good_ocr(m: dict) -> bool:
    return m["ok_chars"] >= 0.985 and m["es"] >= 0.30 and m["short_lines"] <= 0.35 and m["junk_words"] <= 0.02


def gutenberg(stats: dict) -> int:
    d = OUT / "gutenberg"
    d.mkdir(parents=True, exist_ok=True)
    done = d / "gutenberg.done"
    if done.exists():
        return json.loads(done.read_text())["chars"]
    for old in d.glob("*.parquet"):
        old.unlink()
    sink = ParquetSink(d, prefix="gutenberg", max_rows=200)
    seen = 0
    for _, tb in remote_row_groups(GUT, ["id", "text"]):
        for doc_id, text in zip(tb.column("id").to_pylist(), tb.column("text").to_pylist()):
            seen += 1
            text = text or ""
            m = _GUT_START.search(text)
            if m:
                text = text[m.end():]
            m = _GUT_END.search(text)
            if m:
                text = text[: m.start()]
            text = reflow(basic_clean(text))
            if len(text) >= MIN_BOOK_CHARS and spanish_ratio(text[len(text)//2:][:20000], 3000) >= 0.30:
                sink.add(f"gut-{doc_id}", text)
    sink.close()
    done.write_text(json.dumps({"seen": seen, "kept": sink.rows, "chars": sink.chars}))
    print(f"Gutenberg: vistos {seen:,} guardados {sink.rows:,} chars {sink.chars/1e6:.0f}M", flush=True)
    return sink.chars


def pd_books(total: int, target: float) -> int:
    d = OUT / "pd"
    d.mkdir(parents=True, exist_ok=True)
    for name in PD_FILES:
        stem = Path(name).stem
        done = d / f"{stem}.done"
        if done.exists():
            total += json.loads(done.read_text())["chars"]
            continue
        if total >= target:
            break
        for old in d.glob(f"{stem}-*.parquet"):
            old.unlink()
        sink = ParquetSink(d, prefix=stem, max_rows=200)
        seen = 0
        for _, tb in remote_row_groups(PD_REPO + name, ["identifier", "text"]):
            for doc_id, text in zip(tb.column("identifier").to_pylist(), tb.column("text").to_pylist()):
                seen += 1
                text = basic_clean(text or "")
                if len(text) < MIN_BOOK_CHARS or not good_ocr(ocr_quality(text)):
                    continue
                sink.add(f"pd-{doc_id}", reflow(text))
        sink.close()
        done.write_text(json.dumps({"seen": seen, "kept": sink.rows, "chars": sink.chars}))
        total += sink.chars
        print(f"{name}: vistos {seen:,} guardados {sink.rows:,} ({sink.rows/max(seen,1):.0%}) chars "
              f"{sink.chars/1e6:.0f}M | total libros {total/1e9:.2f}G", flush=True)
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-chars", type=float, default=1.5e9, help="~350M tokens x 4.32")
    ap.add_argument("--probe", type=str, default="", help="solo mide calidad OCR de un archivo PD")
    a = ap.parse_args()
    if a.probe:
        for _, tb in remote_row_groups(PD_REPO + a.probe, ["identifier", "title", "text"]):
            for i, (t, title) in enumerate(zip(tb.column("text").to_pylist(), tb.column("title").to_pylist())):
                m = ocr_quality(basic_clean(t or ""))
                print(("OK " if good_ocr(m) else "-- ") + json.dumps({k: round(v, 3) for k, v in m.items()}),
                      (title or "")[:50])
            break
        sys.exit()
    OUT.mkdir(parents=True, exist_ok=True)
    total = gutenberg({})
    total = pd_books(total, a.target_chars)
    print(f"libros: {total/1e9:.2f}G caracteres", flush=True)
