"""Entrenamiento con WSD (warmup–estable–decaimiento) por pasos de tokens fijos (plan, sección 6.2).

Uso (PowerShell, desde la raíz del repo):
    python src\\train.py --config configs\\dami.json            # arranca o reanuda del último checkpoint
    python src\\train.py --config configs\\dami.json --max-steps 200 --run-name prueba   # prueba corta

Rutas: LM_DATA (por defecto F:\\Proyectos\\lm-data). Los tokens se leen de --tok-root si se da
(p. ej. la copia en C: de tok4k para Dami); checkpoints en LM_DATA\\checkpoints\\<run>,
logs en LM_DATA\\logs\\<run>.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import MixtureLoader, evaluate  # noqa: E402
from model import LM, ModelConfig, count_parameters  # noqa: E402

DATA_ROOT = Path(os.environ.get("LM_DATA", r"F:\Proyectos\lm-data"))
REPO = Path(__file__).resolve().parents[1]


def fake_quant(w: torch.Tensor, group: int) -> torch.Tensor:
    """int4 simétrico por grupos en el forward; en el backward pasa el gradiente tal cual (straight-through).

    Entrenamiento consciente de cuantización (plan, sección 8.3): el modelo aprende con los pesos que
    tendrá al exportarse, así la pérdida del archivo int4 queda cerca de la del modelo sin cuantizar.
    """
    o, i = w.shape
    g = w.reshape(o, i // group, group)
    scale = (g.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0).half().float()  # escala fp16, como al exportar
    q = (torch.round(g / scale).clamp(-8, 7) * scale).reshape(o, i)
    return w + (q - w).detach()


def lr_at(step: int, cfg: dict, total: int, decay_start: int) -> float:
    peak = cfg["lr_peak"]
    if step < cfg["warmup_steps"]:
        return peak * (step + 1) / cfg["warmup_steps"]
    if step < decay_start:
        return peak
    x = (step - decay_start) / max(total - decay_start, 1)
    return peak * (1 - math.sqrt(min(x, 1.0)))  # forma 1 - sqrt(x), hasta 0


def schedule(cfg: dict):
    tps = cfg["batch_seqs"] * cfg["model"]["context"]
    total = math.ceil(cfg["target_tokens"] / tps)
    return tps, total, int(round(total * (1 - cfg["decay_frac"])))


def save_atomic(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_status(run_dir: Path, st: dict):
    lines = [f"# STATUS — {st['run']}", "", f"Actualizado: {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    lines += [f"- **{k}**: {v}" for k, v in st.items() if k != "run"]
    (run_dir / "STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--tok-root", default=None, help="carpeta con <fuente>/tokens.bin; por defecto LM_DATA/<tok_dir>")
    ap.add_argument("--max-steps", type=int, default=0, help="detener tras N pasos (prueba de tubería)")
    ap.add_argument("--micro-batch", type=int, default=0)
    ap.add_argument("--target-tokens", type=float, default=0,
                    help="cambiar la meta de tokens al reanudar (solo antes de que empiece el decaimiento)")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    run = a.run_name or cfg["name"]
    if a.micro_batch:
        cfg["micro_batch"] = a.micro_batch
    ckpt_dir, log_dir = DATA_ROOT / "checkpoints" / run, DATA_ROOT / "logs" / run
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    tok_root = Path(a.tok_root) if a.tok_root else DATA_ROOT / cfg["tok_dir"]
    val_root = DATA_ROOT / cfg["tok_dir"] / "val"
    device = "cuda"
    assert torch.cuda.is_available(), "No hay GPU CUDA visible: no se entrena en CPU en silencio."

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])

    mcfg = ModelConfig(**cfg["model"])
    model = LM(mcfg).to(device)
    model.grad_checkpoint = cfg.get("grad_checkpoint", False)
    nparams = count_parameters(model)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if (p.dim() < 2 or n.startswith("embed")) else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=cfg["lr_peak"], betas=tuple(cfg["betas"]), fused=True)
    sources = list(cfg["mix_stable"])
    loader = MixtureLoader(tok_root, sources, mcfg.context, cfg["seed"])

    step, best_val, t_train = 0, float("inf"), 0.0
    last = ckpt_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        loader.load_state(ck["loader"])
        step, best_val, t_train = ck["step"], ck.get("best_val", float("inf")), ck.get("train_seconds", 0.0)
        random.setstate(ck["rng_py"]); np.random.set_state(ck["rng_np"])
        # map_location manda todo a la GPU; los estados de RNG deben volver a CPU como ByteTensor
        torch.set_rng_state(ck["rng_torch"].cpu()); torch.cuda.set_rng_state(ck["rng_cuda"].cpu())
        if "target_tokens" in ck:  # la meta vigente viaja con el checkpoint
            cfg["target_tokens"] = ck["target_tokens"]
        print(f"reanudado en el paso {step}", flush=True)
    if a.target_tokens:
        new = dict(cfg, target_tokens=int(a.target_tokens))
        if step >= schedule(new)[2]:
            sys.exit(f"no se puede cambiar la meta: el paso {step} ya pasó el inicio del decaimiento de la nueva meta")
        print(f"meta de tokens: {cfg['target_tokens']/1e6:,.0f}M -> {new['target_tokens']/1e6:,.0f}M", flush=True)
        cfg["target_tokens"] = new["target_tokens"]

    tps, total, decay_start = schedule(cfg)
    accum = cfg["batch_seqs"] // cfg["micro_batch"]
    assert accum * cfg["micro_batch"] == cfg["batch_seqs"]
    fwd = torch.compile(model) if cfg.get("compile") else model
    resume_cmd = f"python src\\train.py --config {a.config}" + (f" --run-name {run}" if a.run_name else "") + \
                 (f" --tok-root {a.tok_root}" if a.tok_root else "")
    logf = open(log_dir / "train.log", "a", encoding="utf-8")
    meta = {"params": nparams, "tokens_per_step": tps, "total_steps": total, "decay_start": decay_start,
            "accum": accum, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    print(json.dumps(meta), file=logf, flush=True)
    print(json.dumps(meta), flush=True)

    def checkpoint(name: str):
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "loader": loader.state(),
                     "step": step, "best_val": best_val, "train_seconds": t_train, "config": cfg,
                     "target_tokens": cfg["target_tokens"], "rng_py": random.getstate(),
                     "rng_np": np.random.get_state(), "rng_torch": torch.get_rng_state(),
                     "rng_cuda": torch.cuda.get_rng_state()}, ckpt_dir / name)

    # QAT opcional: "qat_start_step" (paso desde el que se entrena con pesos falsamente cuantizados)
    qat_start, qat_group = cfg.get("qat_start_step"), cfg.get("qat_group", 128)
    if qat_start is not None:
        print(f"QAT int4 (grupos de {qat_group}) desde el paso {qat_start}", flush=True)
    ema, t_last_ck, t0, tok_since, last_val = None, time.time(), time.time(), 0, {}
    in_decay = step >= decay_start
    loader.set_weights(cfg["mix_decay"] if in_decay else cfg["mix_stable"])
    end = min(total, step + a.max_steps) if a.max_steps else total
    while step < end:
        if step == decay_start and not in_decay:
            checkpoint("pre_decay.pt")  # se conserva para una versión 1.1
            loader.set_weights(cfg["mix_decay"])
            in_decay = True
        lr = lr_at(step, cfg, total, decay_start)
        for g in opt.param_groups:
            g["lr"] = lr
        ts = time.time()
        loss_acc = 0.0
        qat = qat_start is not None and step >= qat_start
        for _ in range(accum):
            x, y = loader.batch(cfg["micro_batch"], device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if qat:
                    params = {n: fake_quant(p, qat_group) if p.dim() == 2 else p for n, p in model.named_parameters()}
                    loss = functional_call(fwd, params, (x, y), {"loss_chunk": cfg.get("loss_chunk", 0)}) / accum
                else:
                    loss = fwd(x, y, loss_chunk=cfg.get("loss_chunk", 0)) / accum
            loss.backward()
            loss_acc += loss.detach()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        tok_since += tps
        if step % cfg["log_every"] == 0 or step == end:
            lv = float(loss_acc)
            if not math.isfinite(lv):
                print(f"paso {step}: pérdida no finita ({lv}); detengo. Reanuda desde el último checkpoint "
                      f"sano con lr_peak={cfg['lr_if_diverge']}.", flush=True)
                sys.exit(3)
            ema = lv if ema is None else 0.95 * ema + 0.05 * lv
            torch.cuda.synchronize()
            dt = time.time() - t0
            t_train += dt
            tok_s = tok_since / dt
            eta_h = (total - step) * tps / tok_s / 3600
            line = (f"paso {step} | pérdida {lv:.4f} ema {ema:.4f} | lr {lr:.2e} | gnorm {float(gn):.2f} | "
                    f"{tok_s:,.0f} tok/s | meta en {eta_h:.2f} h | mem {torch.cuda.max_memory_allocated()/2**30:.2f} GB")
            print(line, flush=True)
            print(line, file=logf, flush=True)
            t0, tok_since = time.time(), 0
        if step % cfg["val_every"] == 0 or step == end:
            # con QAT activo se valida con los pesos cuantizados (los del entregable int4), no los latentes
            saved = {}
            if qat_start is not None and step >= qat_start:
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if p.dim() == 2:
                            saved[n] = p.detach().clone()
                            p.copy_(fake_quant(p, qat_group))
            last_val = evaluate(model, val_root, sources + ["books"], mcfg.context, device,
                                max_tokens=cfg.get("val_max_tokens", 0))
            if saved:
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in saved:
                            p.copy_(saved[n])
                del saved
            v = last_val.get("mixed", {}).get("loss", float("inf"))
            msg = "val " + " | ".join(f"{s} {r['loss']:.4f} nats {r['bpb']:.4f} bpb" for s, r in last_val.items())
            print(f"paso {step} {msg}", flush=True)
            print(json.dumps({"step": step, "val": last_val}), file=logf, flush=True)
            if v < best_val:
                best_val = v
                checkpoint("best.pt")
            t0 = time.time()
        if step % cfg["ckpt_every_steps"] == 0 or time.time() - t_last_ck > 60 * cfg["ckpt_every_minutes"] \
                or step == end:
            checkpoint("last.pt")
            t_last_ck = time.time()
            write_status(log_dir, {
                "run": run, "paso": f"{step:,} de {total:,}", "tokens": f"{step*tps/1e6:,.1f}M de "
                f"{cfg['target_tokens']/1e6:,.0f}M (meta vigente)", "épocas por fuente": loader.epochs(),
                "pérdida EMA": f"{ema:.4f}" if ema else "-", "validación": json.dumps(
                    {s: {"loss": round(r["loss"], 4), "bpb": round(r["bpb"], 4)} for s, r in last_val.items()}),
                "inicio del decaimiento": f"paso {decay_start:,}", "horas de entrenamiento": f"{t_train/3600:.2f}",
                "comando de reanudación": f"`{resume_cmd}`"})
            t0 = time.time()
    print("fin", flush=True)


if __name__ == "__main__":
    main()
