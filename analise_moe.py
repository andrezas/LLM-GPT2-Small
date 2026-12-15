#!/usr/bin/env python
"""Utilização dos especialistas de um MoE (seção 2.8 do notebook): por tipo de token, por centro e tokens característicos.

  python analise_moe.py --ckpt runs/t2_moe_ativo.pt --texto corpus/val.txt --tokenizador corpus/tokenizer_16k/tokenizer.json \
      --parquet corpus/val.parquet --carga runs/logs/t2_moe_ativo_carga.jsonl --saida analise/t2_moe_ativo

Passa a validação (janelas de 256 tokens, sem sobreposição, como em evaluate.py) pelo modelo e guarda os k especialistas
escolhidos por token em cada camada (hook no roteador; gpt_pt.py não muda). Depois calcula:
  * tipo de token: pontuacao, numero, funcional, citacao (tokens em "(AUTOR, ano)") e outros;
  * centro: cada token herda a sigla_centro do seu documento (o i-ésimo <|endoftext|> fecha a linha i de --parquet;
    a ordem de val.parquet tem de bater com a de val.txt, e isso é conferido);
  * especialização = distância de variação total (TV) entre a distribuição de especialistas do grupo e a global,
    comparada com um piso de ruído: TV de um grupo aleatório do mesmo tamanho (centro: rótulos embaralhados entre
    documentos, 5 vezes; tipo: sorteio de tokens, 5 vezes). TV/piso ≈ 1 significa indistinguível de ruído.
Saídas em --saida: tv_tipo.csv, tv_centro.csv (se --parquet), tokens_por_especialista.csv, carga_final.csv,
mapa_tipo_especialista.png e, com --carga, carga_ao_longo_do_treino.png.
"""
import argparse, json, os, re
import numpy as np
import pandas as pd
import torch
import gpt_pt as G
from evaluate import carregar_modelo

FUNC = set("""de a o que e do da em um para com não uma os no se na por mais as dos como mas ao ele das à seu sua ou quando muito nos já eu também
só pelo pela até isso ela entre depois sem mesmo aos seus quem nas me esse eles você essa num nem suas meu às minha numa pelos elas qual nós lhe deles
essas esses pelas este dele tu te vocês vos lhes meus minhas teu tua nosso nossa nossos nossas dela delas esta estes estas aquele aquela aqueles aquelas
isto aquilo é são foi ser""".split())
PONT = set(".,;:!?()[]{}\"'«»“”‘’-–—/…%*")
CATS = ["pontuacao", "numero", "funcional", "citacao", "outros"]
ANO = re.compile(r"(19|20)\d\d")

def classificar_tokens(ids, tok):
    """Categoria (índice em CATS) de cada token de `ids`. Regras sobre o texto do token; citação = '(' ... ')' com ano, até 20 tokens."""
    strs = [tok.decode([i]).strip() for i in range(tok.n_vocab)]
    cat_tok = np.full(tok.n_vocab, 4, dtype=np.int8)
    for i, s in enumerate(strs):
        if s and all(c in PONT for c in s): cat_tok[i] = 0
        elif s and any(c.isdigit() for c in s) and all(c.isdigit() or c in ".,/-" for c in s): cat_tok[i] = 1
        elif s.lower() in FUNC: cat_tok[i] = 2
    cat = cat_tok[ids]
    cru = [tok.decode([i]) for i in range(tok.n_vocab)]
    ini = None
    for p, i in enumerate(ids):
        s = cru[i]
        if "(" in s: ini = p
        if ini is not None and p - ini > 20: ini = None
        if ")" in s and ini is not None:
            if ANO.search(tok.decode(ids[ini:p + 1].tolist())): cat[ini:p + 1] = 3
            ini = None
    return cat

@torch.no_grad()
def rotear(model, loader):
    """Para cada camada, array (n_tokens, k) com os especialistas escolhidos (hook no roteador; top-k dos logits = top-k das probs)."""
    model.eval()
    k, guardado, hooks = model.cfg["top_k"], [[] for _ in model.trf_blocks], []
    for L, b in enumerate(model.trf_blocks):
        hooks.append(b.ff.router.register_forward_hook(
            lambda mod, inp, out, L=L: guardado[L].append(out.float().topk(k, dim=-1).indices.to(torch.int8).cpu())))
    try:
        for xb, _ in loader:
            model(xb.to(G.device))
    finally:
        for h in hooks: h.remove()
    return [torch.cat(g).numpy() for g in guardado]

def distrib(topi, mascara, E):
    sel = topi[mascara].ravel()
    return np.bincount(sel, minlength=E) / max(1, len(sel))

def tv(p, q): return 0.5 * np.abs(p - q).sum()

def analisar(topi, ids, cat, doc, centro_doc, E, rng):
    N = len(ids)
    linhas_tipo, linhas_centro = [], []
    perms = [centro_doc[rng.permutation(len(centro_doc))][doc] for _ in range(5)] if centro_doc is not None else []
    centro = centro_doc[doc] if centro_doc is not None else None
    for L, t in enumerate(topi):
        glob = distrib(t, np.ones(N, bool), E)
        for c, nome in enumerate(CATS):
            m = cat == c; p = distrib(t, m, E)
            piso = np.mean([tv(distrib(t, np.isin(np.arange(N), rng.choice(N, int(m.sum()), replace=False)), E), glob)
                            for _ in range(5)]) if m.sum() else np.nan
            linhas_tipo.append(dict(camada=L, grupo=nome, n_tokens=int(m.sum()), TV=tv(p, glob), piso_ruido=piso,
                                    **{f"esp{e}": p[e] for e in range(E)}))
        if centro is not None:
            for cn in sorted(set(centro)):
                m = centro == cn; p = distrib(t, m, E)
                piso = np.mean([tv(distrib(t, pc == cn, E), glob) for pc in perms])
                linhas_centro.append(dict(camada=L, grupo=cn, n_tokens=int(m.sum()), TV=tv(p, glob), piso_ruido=piso,
                                          **{f"esp{e}": p[e] for e in range(E)}))
    return pd.DataFrame(linhas_tipo), pd.DataFrame(linhas_centro)

def tokens_por_especialista(topi, ids, tok, E, minimo=200, topn=8):
    """Tokens com maior lift por especialista: P(token vai ao especialista) / P(especialista) (tokens com >= `minimo` ocorrências)."""
    cont_tok = np.bincount(ids, minlength=tok.n_vocab)
    linhas = []
    for L, t in enumerate(topi):
        glob = np.bincount(t.ravel(), minlength=E) / t.size
        for e in range(E):
            usa = (t == e).any(1)
            c_e = np.bincount(ids[usa], minlength=tok.n_vocab)
            lift = np.where(cont_tok >= minimo, (c_e / np.maximum(cont_tok, 1)) / (glob[e] * t.shape[1]), 0)
            linhas.append(dict(camada=L, especialista=e, **{"tokens": " | ".join(tok.decode([int(i)]).strip() or "·" for i in np.argsort(-lift)[:topn])}))
    return pd.DataFrame(linhas)

def carga_final(topi, E):
    linhas = []
    for L, t in enumerate(topi):
        p = np.bincount(t.ravel(), minlength=E) / t.size
        pp = p[p > 0]
        linhas.append(dict(camada=L, carga_max=p.max(), carga_min=p.min(), entropia_norm=float(-(pp * np.log(pp)).sum() / np.log(E)),
                           **{f"esp{e}": p[e] for e in range(E)}))
    return pd.DataFrame(linhas)

def figuras(df_tipo, saida, E, carga_jsonl):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    camadas = sorted(df_tipo["camada"].unique())
    fig, ax = plt.subplots(1, len(camadas), figsize=(3.5 * len(camadas), 2.8), sharey=True, squeeze=False)
    for L in camadas:
        M = df_tipo[df_tipo["camada"] == L][[f"esp{e}" for e in range(E)]].to_numpy()
        im = ax[0, L].imshow(M, aspect="auto", cmap="viridis", vmin=0, vmax=0.5)
        ax[0, L].set_title(f"camada {L}"); ax[0, L].set_xlabel("especialista"); ax[0, L].set_xticks(range(E))
    ax[0, 0].set_yticks(range(len(CATS))); ax[0, 0].set_yticklabels(CATS)
    fig.colorbar(im, ax=ax[0].tolist(), label="fração das atribuições do grupo")
    fig.savefig(os.path.join(saida, "mapa_tipo_especialista.png"), dpi=150, bbox_inches="tight"); plt.close(fig)
    if carga_jsonl:
        with open(carga_jsonl) as f: reg = [json.loads(l) for l in f]
        fig, a = plt.subplots(figsize=(5.5, 3.4))
        for L in range(len(reg[0]["carga"])):
            a.plot([r["passo"] for r in reg], [max(r["carga"][L]) for r in reg], "o-", label=f"camada {L}")
        a.axhline(1 / E, ls="--", c="gray", label=f"uniforme ({100 / E:.1f}%)")
        a.set_xlabel("passo"); a.set_ylabel("carga do especialista mais usado"); a.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(saida, "carga_ao_longo_do_treino.png"), dpi=150); plt.close(fig)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--texto", required=True); ap.add_argument("--tokenizador", required=True)
    ap.add_argument("--parquet", help="val.parquet com a coluna sigla_centro (mesma ordem de val.txt); sem ele, só a análise por tipo")
    ap.add_argument("--carga", help="logs/<exp>_carga.jsonl, para a figura da carga ao longo do treino")
    ap.add_argument("--saida", default="analise_moe"); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=None, help="só para testes rápidos")
    a = ap.parse_args()

    modelo, cfg, tipo, _ = carregar_modelo(a.ckpt)
    if tipo != "moe": raise SystemExit(f"{a.ckpt} é '{tipo}', não um MoE.")
    E, ctx = cfg["n_experts"], cfg["context_length"]
    tok = G.TokenizadorUFCG(a.tokenizador)
    with open(a.texto, encoding="utf-8") as f: ids_all = G.tokenizar_texto(f.read(), tok)
    if a.max_tokens: ids_all = ids_all[:a.max_tokens]
    loader = G.criar_dataloader(ids_all, a.batch, ctx, ctx, shuffle=False, drop_last=False, num_workers=0)
    topi = rotear(modelo, loader)
    N = topi[0].shape[0]
    ids = ids_all[:N].astype(np.int64)
    cat = classificar_tokens(ids, tok)
    eot = ids == tok.eot_id
    doc = np.cumsum(eot) - eot                                     # índice do documento de cada token
    centro_doc = None
    if a.parquet:
        df = pd.read_parquet(a.parquet)
        if not a.max_tokens:
            assert (ids_all == tok.eot_id).sum() == len(df), "nº de documentos difere entre o texto e o parquet"
        doc = np.minimum(doc, len(df) - 1)
        centro_doc = df["sigla_centro"].to_numpy()
    os.makedirs(a.saida, exist_ok=True)
    rng = np.random.default_rng(0)
    df_tipo, df_centro = analisar(topi, ids, cat, doc, centro_doc, E, rng)
    for nome, d in (("tipo", df_tipo), ("centro", df_centro)):
        if len(d):
            d["TV/piso"] = d["TV"] / d["piso_ruido"]
            d.to_csv(os.path.join(a.saida, f"tv_{nome}.csv"), index=False)
            print(f"\n=== especialização por {nome} (média entre camadas; TV/piso ≈ 1 → indistinguível de ruído) ===")
            print(d.groupby("grupo")[["n_tokens", "TV", "piso_ruido", "TV/piso"]].mean().round(3).sort_values("TV/piso", ascending=False).to_string())
    tokens_por_especialista(topi, ids, tok, E).to_csv(os.path.join(a.saida, "tokens_por_especialista.csv"), index=False)
    cf = carga_final(topi, E); cf.to_csv(os.path.join(a.saida, "carga_final.csv"), index=False)
    print("\n=== carga na validação (uniforme = %.3f) ===" % (1 / E)); print(cf[["camada", "carga_max", "carga_min", "entropia_norm"]].round(3).to_string(index=False))
    figuras(df_tipo, a.saida, E, a.carga)
    print(f"\n{N:,} tokens analisados; arquivos em {a.saida}/")

if __name__ == "__main__":
    main()
