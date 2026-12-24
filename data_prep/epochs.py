"""Épocas por fuente y modelo con los tokens REALES medidos (tok4k/summary.json y tok16k/summary.json).

Reimplementa la función `epocas` de calculos/calculo_plan.py del plan (esa carpeta no estaba
disponible): tokens usados de una fuente = meta x (0.8 x peso estable + 0.2 x peso de decaimiento).
Se detiene con error si alguna fuente pasaría de 3 épocas (plan, sección 4.2).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA_ROOT  # noqa: E402

MAX_EPOCHS = 3.0
DECAY_FRAC = 0.2
MODELS = {
    "dami": {"tok": "4k", "target": 2800e6,
             "stable": {"web": 0.20, "wiki": 0.30, "stories": 0.50, "books": 0.0},
             "decay": {"web": 0.05, "wiki": 0.35, "stories": 0.60, "books": 0.0}},
    "mifu": {"tok": "16k", "target": 4800e6,
             "stable": {"web": 0.50, "wiki": 0.25, "stories": 0.20, "books": 0.05},
             "decay": {"web": 0.30, "wiki": 0.35, "stories": 0.30, "books": 0.05}},
    "tiki": {"tok": "16k", "target": 5800e6,
             "stable": {"web": 0.55, "wiki": 0.25, "stories": 0.15, "books": 0.05},
             "decay": {"web": 0.35, "wiki": 0.35, "stories": 0.20, "books": 0.10}},
}


def epochs(model: str, sizes: dict) -> dict:
    m = MODELS[model]
    out = {}
    for src in m["stable"]:
        used = m["target"] * ((1 - DECAY_FRAC) * m["stable"][src] + DECAY_FRAC * m["decay"][src])
        avail = sizes.get(src, 0)
        out[src] = {"used_M": round(used / 1e6), "available_M": round(avail / 1e6),
                    "epochs": round(used / avail, 2) if avail else (0.0 if used == 0 else float("inf"))}
    return out


def main() -> None:
    ok = True
    report = {}
    for model, m in MODELS.items():
        p = DATA_ROOT / f"tok{m['tok']}" / "summary.json"
        if not p.exists():
            print(f"{model}: falta {p}")
            continue
        sizes = {s: v["tokens"] for s, v in json.loads(p.read_text()).items()}
        report[model] = epochs(model, sizes)
        print(f"\n{model} (meta {m['target']/1e6:,.0f}M tokens de {m['tok']}):")
        for src, r in report[model].items():
            flag = "  <-- PASA DE 3" if r["epochs"] > MAX_EPOCHS else ""
            print(f"  {src:8s} usa {r['used_M']:>6,}M de {r['available_M']:>6,}M  -> {r['epochs']} épocas{flag}")
            ok &= r["epochs"] <= MAX_EPOCHS
    (DATA_ROOT / "epochs.json").write_text(json.dumps(report, indent=1))
    if not ok:
        sys.exit("ERROR: alguna fuente pasa de 3 épocas; baja su proporción y sube la de web (plan 4.2).")


if __name__ == "__main__":
    main()
