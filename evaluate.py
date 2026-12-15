#!/usr/bin/env python
"""Calcula o BPB (bits por byte) de um checkpoint sobre um arquivo de texto.

  python evaluate.py --ckpt runs/t4_rope.pt --texto corpus/val.txt --tokenizador corpus/tokenizer_16k/tokenizer.json

O texto pode ter vários documentos separados por uma linha "<|endoftext|>" (como train.txt/val.txt) ou ser um texto só.
A tokenização, as janelas (sem sobreposição, tamanho = contexto do modelo) e a contagem de bytes são as mesmas do treino,
então rodar em val.txt reproduz o BPB de validação do notebook. --contexto L avalia com janelas de L tokens (extrapolação do RoPE).
"""
import argparse, hashlib, json, sys
import torch
import gpt_pt as G

def sha256(caminho):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def carregar_modelo(caminho):
    ck = torch.load(caminho, map_location="cpu", weights_only=False)
    cfg = ck["extra"]["cfg"] if "cfg" in ck.get("extra", {}) else {**G.GPT_CONFIG}
    cfg = {**cfg, "attn_impl": "sdpa"}
    tipo = G.tipo_do_estado(ck["model"])
    m = G.MODELOS[tipo](cfg)
    m.load_state_dict(ck["model"])
    return m.to(G.device).eval(), cfg, tipo, ck.get("passo")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--texto", required=True)
    ap.add_argument("--tokenizador", required=True, help="caminho do tokenizer.json")
    ap.add_argument("--contexto", type=int, default=None, help="tamanho da janela (padrão: contexto de treino)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=None, help="só para testes rápidos: usa os N primeiros tokens")
    ap.add_argument("--json", action="store_true", help="imprime só um JSON")
    a = ap.parse_args()

    modelo, cfg, tipo, passo = carregar_modelo(a.ckpt)
    L = a.contexto or cfg["context_length"]
    if tipo != "rope" and L > cfg["context_length"]:
        sys.exit(f"Modelo '{tipo}' tem embedding posicional de {cfg['context_length']} posições; --contexto {L} é impossível.")
    tok = G.TokenizadorUFCG(a.tokenizador)
    with open(a.texto, encoding="utf-8") as f:
        ids = G.tokenizar_texto(f.read(), tok)
    if a.max_tokens: ids = ids[: a.max_tokens]
    bpt = G.tabela_bytes_por_token(tok)
    loader = G.criar_dataloader(ids, a.batch, L, L, shuffle=False, drop_last=False, num_workers=0)
    r = G.avaliar(modelo, loader, bpt, amp=False)
    r.update(ckpt=a.ckpt, sha256=sha256(a.ckpt), tipo=tipo, passo_ckpt=passo, contexto=L, params=G.n_params(modelo),
             tokens_no_texto=int(len(ids)))
    if a.json:
        print(json.dumps(r, ensure_ascii=False))
    else:
        print(f"checkpoint : {a.ckpt} ({tipo}, passo {passo})\nsha256     : {r['sha256']}\ncontexto   : {L}")
        print(f"tokens avaliados: {r['tokens']:,} | bytes: {r['bytes']:,}")
        print(f"loss {r['loss']:.4f} | perplexidade {r['ppl']:.2f} | BPB {r['bpb']:.4f}")

if __name__ == "__main__":
    main()
