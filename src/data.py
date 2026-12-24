"""Cargador con mezcla por micro-batch y evaluación por fuente (plan, secciones 4.3.2 y 4.3.9).

Cada fuente es un binario uint16 (tokens.bin) leído con memmap. Se divide en bloques de T+1 tokens
(con paso T) y cada época recorre los bloques en un orden barajado con semilla (semilla + época).
Cada secuencia de un micro-batch elige su fuente al azar según los pesos vigentes (estables o de
decaimiento), así que todas las fuentes se mezclan en cada paso. El estado (época y posición por
fuente, más el RNG de elección) se guarda en el checkpoint para reanudar con los mismos datos.
"""
import math
from pathlib import Path

import numpy as np
import torch


class SourceStream:
    """Secuencias de T+1 tokens (paso T) de una fuente, cada una vista una vez por época.

    Para que el HDD no sea el cuello de botella (una lectura aleatoria de 1 KB por secuencia daba
    ~39k tokens/s, medido), las secuencias se agrupan en superbloques de SB secuencias contiguas.
    Cada época recorre los superbloques en orden barajado, en grupos de POOL superbloques; se lee el
    grupo completo (POOL lecturas grandes) y se barajan sus secuencias. pos cuenta secuencias
    servidas en la época, así que (época, pos) basta para reanudar exactamente.
    """

    SB = 128   # secuencias por superbloque (~128 KB con T=512)
    POOL = 64  # superbloques por grupo barajado

    def __init__(self, path: Path, T: int, seed: int):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.T, self.seed = T, seed
        self.n_blocks = (len(self.data) - 1) // T
        self.n_sb = (self.n_blocks + self.SB - 1) // self.SB
        self.epoch, self.pos = 0, 0
        self._key = None
        self._group = None

    def _load_group(self, g: int) -> np.ndarray:
        """Secuencias (barajadas) del grupo g de la época actual."""
        key = (self.epoch, g)
        if self._key != key:
            perm = np.random.default_rng(self.seed + 1000 * self.epoch).permutation(self.n_sb)
            sbs = np.sort(perm[g * self.POOL : (g + 1) * self.POOL])  # orden de disco: lecturas secuenciales
            seqs = []
            for sb in sbs:
                b0, b1 = sb * self.SB, min((sb + 1) * self.SB, self.n_blocks)
                chunk = np.asarray(self.data[b0 * self.T : b1 * self.T + 1])
                idx = np.arange(b1 - b0)[:, None] * self.T + np.arange(self.T + 1)[None, :]
                seqs.append(chunk[idx])
            grp = np.concatenate(seqs)
            rng = np.random.default_rng((self.seed, self.epoch, g))
            self._group = grp[rng.permutation(len(grp))]
            self._key = key
            self._group_start = self._starts[g]
        return self._group

    @property
    def _starts(self):
        # índice de la primera secuencia de cada grupo (los grupos tienen tamaños iguales salvo el que
        # contiene el último superbloque, que puede ser más corto)
        if getattr(self, "_starts_epoch", None) != self.epoch:
            perm = np.random.default_rng(self.seed + 1000 * self.epoch).permutation(self.n_sb)
            sizes = np.full(self.n_sb, self.SB)
            sizes[-1] = self.n_blocks - (self.n_sb - 1) * self.SB
            per_group = [int(sizes[perm[i : i + self.POOL]].sum()) for i in range(0, self.n_sb, self.POOL)]
            self._starts_cache = np.concatenate([[0], np.cumsum(per_group)])
            self._starts_epoch = self.epoch
        return self._starts_cache

    def take(self, n: int) -> np.ndarray:
        out = np.empty((n, self.T + 1), dtype=np.int64)
        i = 0
        while i < n:
            if self.pos >= self.n_blocks:  # se acabó la fuente: nueva época con otro barajado
                self.epoch, self.pos = self.epoch + 1, 0
            starts = self._starts
            g = int(np.searchsorted(starts, self.pos, side="right") - 1)
            grp = self._load_group(g)
            off = self.pos - int(starts[g])
            k = min(n - i, len(grp) - off)
            out[i : i + k] = grp[off : off + k]
            i += k
            self.pos += k
        return out

    def epochs_done(self) -> float:
        return self.epoch + self.pos / self.n_blocks


class MixtureLoader:
    def __init__(self, tok_root: Path, sources: list[str], T: int, seed: int):
        self.T = T
        self.streams = {s: SourceStream(Path(tok_root) / s / "tokens.bin", T, seed + 17 * i)
                        for i, s in enumerate(sources)}
        self.rng = np.random.default_rng(seed)
        self.weights = None

    def set_weights(self, weights: dict):
        w = {s: weights.get(s, 0.0) for s in self.streams}
        tot = sum(w.values())
        self.names = list(w)
        self.p = np.array([w[s] / tot for s in self.names])

    def batch(self, B: int, device: str):
        counts = self.rng.multinomial(B, self.p)
        parts = [self.streams[s].take(int(c)) for s, c in zip(self.names, counts) if c]
        arr = np.concatenate(parts)
        arr = arr[self.rng.permutation(B)]
        x = torch.from_numpy(arr[:, :-1]).to(device, non_blocking=True)
        y = torch.from_numpy(arr[:, 1:]).to(device, non_blocking=True)
        return x, y

    def state(self) -> dict:
        return {"rng": self.rng.bit_generator.state,
                "streams": {s: (st.epoch, st.pos) for s, st in self.streams.items()}}

    def load_state(self, d: dict):
        self.rng.bit_generator.state = d["rng"]
        for s, (e, p) in d["streams"].items():
            if s in self.streams:
                self.streams[s].epoch, self.streams[s].pos = e, p

    def epochs(self) -> dict:
        return {s: round(st.epochs_done(), 4) for s, st in self.streams.items()}


@torch.no_grad()
def evaluate(model, val_root: Path, sources: list[str], T: int, device: str, batch: int = 16,
             max_tokens: int = 0) -> dict:
    """Pérdida de validación por fuente y mezclada, en nats/token y bits por byte.

    El flujo de validación de cada fuente (documentos separados por <|fin|>) se corta en secuencias
    de T tokens sin solapar. bits por byte = suma de nats / (ln 2 x bytes UTF-8 del texto); con
    max_tokens>0 se evalúa solo un prefijo y los bytes se prorratean por documentos completos.
    """
    model.eval()
    res, tot_nats, tot_tok, tot_bytes = {}, 0.0, 0, 0
    for s in sources:
        p = Path(val_root) / f"{s}.bin"
        if not p.exists():
            continue
        data = np.fromfile(p, dtype=np.uint16).astype(np.int64)
        doc_tok = np.load(Path(val_root) / f"{s}_doc_tokens.npy")
        doc_bytes = np.load(Path(val_root) / f"{s}_doc_bytes.npy")
        if max_tokens and len(data) > max_tokens:
            k = max(1, int(np.searchsorted(np.cumsum(doc_tok), max_tokens)))
            data, nbytes = data[: int(doc_tok[:k].sum())], int(doc_bytes[:k].sum())
        else:
            nbytes = int(doc_bytes.sum())
        n_seq = (len(data) - 1) // T
        nats, ntok = 0.0, 0
        for i in range(0, n_seq, batch):
            j = min(n_seq, i + batch)
            chunk = torch.from_numpy(np.stack([data[k * T : k * T + T + 1] for k in range(i, j)])).to(device)
            # en CPU sin instrucciones bf16, el autocast bf16 es mucho más lento que fp32
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled="cuda" in str(device)):
                loss = model(chunk[:, :-1], chunk[:, 1:], reduction="sum", loss_chunk=4096)
            nats += float(loss)
            ntok += chunk[:, 1:].numel()
        # bytes cubiertos por los tokens evaluados (el resto final que no llena una secuencia se descuenta)
        cov = nbytes * ntok / max(len(data) - 1, 1)
        res[s] = {"loss": nats / ntok, "bpb": nats / (math.log(2) * cov), "tokens": ntok}
        tot_nats, tot_tok, tot_bytes = tot_nats + nats, tot_tok + ntok, tot_bytes + cov
    if tot_tok:
        res["mixed"] = {"loss": tot_nats / tot_tok, "bpb": tot_nats / (math.log(2) * tot_bytes), "tokens": tot_tok}
    model.train()
    return res
