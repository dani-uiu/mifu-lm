"""Utilidades comunes de la preparación de datos: rutas, limpieza, normalización y hashes.

Todos los datos pesados viven fuera de git, en LM_DATA (por defecto F:\\Proyectos\\lm-data,
porque C: no tiene espacio suficiente).
"""
import hashlib
import os
import re
import unicodedata
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DATA_ROOT = Path(os.environ.get("LM_DATA", r"F:\Proyectos\lm-data"))
RAW = DATA_ROOT / "raw"
CLEAN = DATA_ROOT / "clean"
VAL = DATA_ROOT / "val"

SOURCES = ("web", "wiki", "stories", "books")

# Esquema único para el texto limpio de todas las fuentes.
CLEAN_SCHEMA = pa.schema([("id", pa.string()), ("text", pa.string())])

MIN_CHARS = 50

# Palabras funcionales muy frecuentes en español; sirven como clasificador ligero de idioma.
_ES_STOP = set(
    "de la que el en y a los se del las un por con no una su para es al lo como más "
    "pero sus le ya o fue este ha sí porque esta son entre cuando muy sin sobre también "
    "me hasta hay donde quien desde todo nos durante todos uno les ni contra otros ese "
    "eso ante ellos e esto mí antes algunos qué unos yo otro otras otra él tanto esa "
    "estos mucho quienes nada muchos cual poco ella estar estas algunas algo nosotros "
    "era había tiene están dijo".split()
)
_WORD = re.compile(r"[a-záéíóúüñ]+", re.IGNORECASE)

# Líneas de boilerplate evidente (menús, cookies, avisos legales repetidos).
_BOILER = re.compile(
    r"(utilizamos cookies|usamos cookies|política de cookies|aceptar cookies|"
    r"todos los derechos reservados|aviso legal|política de privacidad|"
    r"suscríbete a nuestro|inicia sesión|iniciar sesión|regístrate|"
    r"compartir en (facebook|twitter|whatsapp)|haz clic aquí|leer más|"
    r"copyright ©|© \d{4})",
    re.IGNORECASE,
)


def spanish_ratio(text: str, max_words: int = 400) -> float:
    """Fracción de palabras (de las primeras max_words) que son palabras funcionales del español."""
    words = _WORD.findall(text[:5000].lower())[:max_words]
    if not words:
        return 0.0
    return sum(w in _ES_STOP for w in words) / len(words)


def strip_boilerplate(text: str) -> str:
    """Quita líneas cortas que son boilerplate evidente. Deja el resto tal cual."""
    if not _BOILER.search(text):
        return text
    keep = [ln for ln in text.split("\n") if not (len(ln) < 200 and _BOILER.search(ln))]
    return "\n".join(keep)


# Caracteres de control e invisibles (categoría Unicode C), salvo \n y \t. Con regex es ~20x más
# rápido que revisar unicodedata.category carácter por carácter.
_CTRL = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u00ad\u200b-\u200f\u2028-\u202e\u2060-\u206f"
    "\ufeff\ufff0-\uffff\ue000-\uf8ff\ud800-\udfff]"
)
_TRAIL_WS = re.compile(r"[ \t]+\n")
_MANY_NL = re.compile(r"\n{3,}")


def basic_clean(text: str) -> str:
    """Normaliza Unicode (NFC), quita caracteres de control y espacios sobrantes."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = _CTRL.sub("", text)
    text = _TRAIL_WS.sub("\n", text)
    text = _MANY_NL.sub("\n\n", text)
    return text.strip()


def norm_for_hash(text: str) -> str:
    """Texto normalizado para deduplicación exacta: minúsculas y espacios colapsados."""
    return " ".join(text.lower().split())


def text_hash(text: str) -> int:
    """Hash de 64 bits del texto normalizado (como entero con signo, cabe en int64)."""
    h = hashlib.blake2b(norm_for_hash(text).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little", signed=True)


def shingles(text: str, n: int = 8) -> list[int]:
    """Hashes de n-gramas de palabras, para detectar casi-duplicados de validación."""
    w = norm_for_hash(text).split()
    out = []
    for i in range(0, max(len(w) - n + 1, 0)):
        h = hashlib.blake2b(" ".join(w[i : i + n]).encode("utf-8"), digest_size=8).digest()
        out.append(int.from_bytes(h, "little", signed=True))
    return out


class ParquetSink:
    """Escribe filas (id, text) en archivos parquet de ~max_rows filas, con escritura atómica."""

    def __init__(self, out_dir: Path, prefix: str = "part", max_rows: int = 100_000):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.max_rows = max_rows
        self.ids: list[str] = []
        self.texts: list[str] = []
        self.n_files = len(list(self.out_dir.glob(f"{prefix}-*.parquet")))
        self.rows = 0
        self.chars = 0

    def add(self, doc_id: str, text: str) -> None:
        self.ids.append(doc_id)
        self.texts.append(text)
        self.rows += 1
        self.chars += len(text)
        if len(self.ids) >= self.max_rows:
            self.flush()

    def flush(self) -> None:
        if not self.ids:
            return
        table = pa.table({"id": self.ids, "text": self.texts}, schema=CLEAN_SCHEMA)
        final = self.out_dir / f"{self.prefix}-{self.n_files:05d}.parquet"
        tmp = final.with_suffix(".tmp")
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, final)
        self.n_files += 1
        self.ids, self.texts = [], []

    def close(self) -> None:
        self.flush()


def remote_row_groups(repo_path: str, columns: list[str], skip: int = 0, retries: int = 8):
    """Lee un parquet remoto de Hugging Face row group por row group, bajando SOLO las columnas
    pedidas (lecturas por rango). Reintenta con espera creciente si la red falla.
    Produce (índice_row_group, pyarrow.Table)."""
    import time

    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    attempt = 0
    while True:
        try:
            with fs.open(repo_path, "rb", block_size=1 << 20, cache_type="none") as f:
                pf = pq.ParquetFile(f, pre_buffer=True)  # columnas de un row group en 1 petición
                n = pf.metadata.num_row_groups
                for rg in range(skip, n):
                    yield rg, pf.read_row_group(rg, columns=columns)
                    skip = rg + 1
                    attempt = 0
            return
        except Exception as e:  # red inestable: reintentar desde el último row group completo
            attempt += 1
            if attempt > retries:
                raise
            wait = min(300, 10 * 2 ** (attempt - 1))
            print(f"[reintento {attempt}] {repo_path} rg {skip}: {e!r}; espero {wait}s", flush=True)
            time.sleep(wait)
            fs = HfFileSystem(skip_instance_cache=True)


def iter_parquet_dir(d: Path, columns=("id", "text"), batch_size: int = 10_000):
    """Itera lotes (pyarrow.RecordBatch) de todos los parquet de una carpeta, en orden."""
    for f in sorted(Path(d).glob("*.parquet")):
        pf = pq.ParquetFile(f)
        yield from pf.iter_batches(batch_size=batch_size, columns=list(columns))
