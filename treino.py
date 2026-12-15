#!/usr/bin/env python
"""Treina uma configuração (1 época) a partir de configs/<exp>.json. Um comando por experimento:

  python treino.py --exp t1_vanilla --dados corpus --saida runs

Gera runs/<exp>.pt (checkpoint, retoma sozinho se existir), runs/logs/<exp>.csv, runs/resultados.json e, nos MoE,
runs/logs/<exp>_carga.jsonl (carga por especialista a cada validação). Mesmo procedimento do notebook atividade1_pos_v3.ipynb.
"""
import argparse, csv, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
import gpt_pt as G
from gpt_pt import device
from evaluate import sha256

OPT_PADRAO = dict(amp=True, sdpa=True, fused=True, compile=True)

def criar_otimizador(model, lr, weight_decay=0.1, fused=False):
    com = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    sem = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    kw = {"fused": True} if (fused and device.type == "cuda") else {}
    return torch.optim.AdamW([{"params": com, "weight_decay": weight_decay}, {"params": sem, "weight_decay": 0.0}],
                             lr=lr, **kw)                    # betas padrão (0,9; 0,999), como no Apêndice D

def lr_no_passo(passo, total, lr_max, warmup, lr_inicial=3e-5, lr_min=1e-6):
    if passo < warmup:                                   # warmup linear de lr_inicial até lr_max
        return lr_inicial + passo * (lr_max - lr_inicial) / warmup
    progresso = (passo - warmup) / (total - warmup)      # cosseno de lr_max até lr_min
    return lr_min + (lr_max - lr_min) * 0.5 * (1 + math.cos(math.pi * progresso))

def salvar_ckpt(caminho, model, opt, scaler, passo, epoca, lote, sched, extra):
    estado = {"model": model.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
              "passo": passo, "epoca": epoca, "lote_na_epoca": lote, "sched": sched, "rng": torch.get_rng_state(),
              "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None, "extra": extra}
    torch.save(estado, caminho + ".tmp"); os.replace(caminho + ".tmp", caminho)       # troca atômica

COLS = ["passo", "tokens", "lr", "train_loss", "grad_norm", "val_loss", "val_ppl", "val_bpb", "tok_s", "mem_pico_mb", "tempo_s"]

def treinar(c, train_ids, val_ids, bpt, saida, max_passos=None):
    o = {**OPT_PADRAO, **c.get("opts", {})}
    amp = o["amp"] and device.type == "cuda"
    cfg = {**G.GPT_CONFIG, **c.get("cfg", {}), "attn_impl": "sdpa" if o["sdpa"] else "manual"}
    guardar, nome, lr_max, warmup = c.get("guardar", True), c["nome"], c["lr_max"], c.get("warmup", 100)
    aux_coef, clip, wd = c.get("aux_coef", 0.0), 1.0, 0.1
    ctx, B = cfg["context_length"], G.BATCH_SIZE
    val_loader = G.criar_dataloader(val_ids, B, ctx, ctx, shuffle=False, drop_last=False)
    n_lotes = len(G.criar_dataloader(train_ids, B, ctx, ctx, num_workers=0))

    torch.manual_seed(c.get("semente", 123))
    model = G.MODELOS[c["modelo"]](cfg).to(device)
    opt = criar_otimizador(model, lr_max, wd, fused=o["fused"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    total = max_passos or c.get("max_passos") or n_lotes
    sched = dict(lr_max=lr_max, warmup=warmup, total=total, lr_inicial=3e-5, lr_min=1e-6)
    ck_path, log_path = os.path.join(saida, f"{nome}.pt"), os.path.join(saida, "logs", f"{nome}.csv")

    passo, epoca, lote0, t_acum = 0, 0, 0, 0.0
    if guardar and os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); scaler.load_state_dict(ck["scaler"])
        torch.set_rng_state(ck["rng"].cpu())
        if ck["cuda_rng"] is not None and device.type == "cuda": torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        passo, epoca, lote0, t_acum = ck["passo"], ck["epoca"], ck["lote_na_epoca"], ck["extra"].get("tempo_s", 0.0)
        print(f"[retomada] {nome}: passo {passo}/{total}")
    if guardar:
        os.makedirs(os.path.join(saida, "logs"), exist_ok=True)
        if not (passo > 0 and os.path.exists(log_path)):
            with open(log_path, "w", newline="") as f: csv.writer(f).writerow(COLS)
            cp = os.path.join(saida, "logs", f"{nome}_carga.jsonl")
            if os.path.exists(cp): os.remove(cp)             # execução nova: não acumular carga de execuções antigas
    def log(**kw):
        with open(log_path, "a", newline="") as f: csv.writer(f).writerow([kw.get(k, "") for k in COLS])

    run = torch.compile(model) if (o["compile"] and device.type == "cuda") else model
    model.train()
    aval_cada, tok_passo = max(1, total // 10), B * ctx
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats()
    acum, acum_n, gn = torch.zeros((), device=device), 0, float("nan")
    t_jan, p_jan, ini = None, 0, passo        # janela de tokens/s: começa 20 passos após o início; exclui avaliação e checkpoint
    t_ini = time.time()

    while passo < total:
        for xb, yb in G.lotes_da_epoca(train_ids, epoca, lote0, B, ctx):
            if passo >= total: break
            lr = lr_no_passo(passo, total, lr_max, warmup)
            for g in opt.param_groups: g["lr"] = lr
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                saida_m = run(xb)
            logits, aux = saida_m if isinstance(saida_m, tuple) else (saida_m, None)
            loss_lm = F.cross_entropy(logits.float().flatten(0, 1), yb.flatten())
            loss = loss_lm + (aux_coef * aux if aux is not None else 0.0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)                                   # clipping vê os gradientes reais
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if passo >= warmup else float("inf"))   # sem clipping no warmup
            scaler.step(opt); scaler.update()
            passo += 1; lote0 += 1; acum += loss_lm.detach(); acum_n += 1
            if passo == ini + 20: sync(); t_jan, p_jan = time.time(), passo
            if guardar and passo % 10 == 0:
                sync()
                ts = (passo - p_jan) * tok_passo / (time.time() - t_jan) if (t_jan and passo > p_jan) else ""
                mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else ""
                log(passo=passo, tokens=passo * tok_passo, lr=lr, train_loss=(acum / acum_n).item(), grad_norm=float(gn),
                    tok_s=ts, mem_pico_mb=mem, tempo_s=t_acum + time.time() - t_ini)
                acum.zero_(); acum_n = 0
            if c.get("aval", True) and (passo % aval_cada == 0 or passo == total):
                t0 = time.time(); sync()
                r = G.avaliar(model, val_loader, bpt, amp=amp)
                print(f"passo {passo:5d}/{total} | lr {lr:.2e} | val loss {r['loss']:.3f} | ppl {r['ppl']:.1f} | bpb {r['bpb']:.3f}")
                if guardar: log(passo=passo, tokens=passo * tok_passo, lr=lr, val_loss=r["loss"], val_ppl=r["ppl"],
                                val_bpb=r["bpb"], tempo_s=t_acum + time.time() - t_ini)
                if c["modelo"] == "moe" and guardar:                   # monitoramento do roteamento
                    carga = G.medir_carga(model, val_loader, max_lotes=20, amp=amp)
                    with open(os.path.join(saida, "logs", f"{nome}_carga.jsonl"), "a") as f:
                        f.write(json.dumps({"passo": passo, "carga": carga}) + "\n")
                    print(f"   roteamento: carga máx. entre camadas {max(G.resumo_carga(x)['carga_max'] for x in carga):.1%} (uniforme 12,5%)")
                if t_jan is not None: t_jan += time.time() - t0
            if guardar and (passo % 500 == 0 or passo == total):
                t0 = time.time()
                salvar_ckpt(ck_path, model, opt, scaler, passo, epoca, lote0, sched,
                            {"tempo_s": t_acum + time.time() - t_ini, "cfg": cfg, "opts": o, "config": c})
                if t_jan is not None: t_jan += time.time() - t0
        if passo < total: epoca += 1; lote0 = 0
    sync()
    ts = (passo - p_jan) * tok_passo / (time.time() - t_jan) if (t_jan and passo > p_jan) else None
    res = {"nome": nome, "passos": passo, "tempo_s": t_acum + time.time() - t_ini, "params": G.n_params(model), "tok_s": ts,
           "mem_pico_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None}
    if c["modelo"] == "moe": res["params_total_ativos_experts"] = G.contar_params(model)
    if c.get("avaliar_no_fim", c.get("aval", True)): res.update({f"val_{k}": v for k, v in G.avaliar(model, val_loader, bpt, amp=amp).items()})
    if guardar: res["sha256"] = sha256(ck_path)
    return model, res

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="nome em configs/<exp>.json")
    ap.add_argument("--dados", required=True, help="pasta com train.txt, val.txt e tokenizer_16k/")
    ap.add_argument("--saida", default="runs")
    ap.add_argument("--max-passos", type=int, default=None, help="só para testes rápidos")
    ap.add_argument("--sem-compile", action="store_true")
    a = ap.parse_args()
    c = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", f"{a.exp}.json")))
    if a.sem_compile: c.setdefault("opts", {})["compile"] = False
    os.makedirs(a.saida, exist_ok=True)
    tok = G.TokenizadorUFCG(os.path.join(a.dados, "tokenizer_16k", "tokenizer.json"))
    cache = os.path.join(a.saida, "cache_ids")
    train_ids, val_ids = G.pre_tokenizar(a.dados, "train", tok, cache), G.pre_tokenizar(a.dados, "val", tok, cache)
    print(f"{c['nome']}: treino {len(train_ids):,} tokens | validação {len(val_ids):,} tokens | dispositivo {device}")
    _, res = treinar(c, train_ids, val_ids, G.tabela_bytes_por_token(tok), a.saida, a.max_passos)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, ensure_ascii=False))
    pr = os.path.join(a.saida, "resultados.json")
    todos = json.load(open(pr)) if os.path.exists(pr) else {}
    todos[res["nome"]] = res; json.dump(todos, open(pr, "w"), indent=1)

if __name__ == "__main__":
    main()
