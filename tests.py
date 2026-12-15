#!/usr/bin/env python
"""Testes unitários (CPU, poucos segundos): python tests.py   (ou: pytest tests.py)

Cobrem o que o notebook testava e que não estava nos scripts: atenção SDPA × manual, MoE (formas, top-2, gradientes,
loss auxiliar, orçamento de parâmetros), RoPE (rotação, posição relativa, extrapolação), causalidade dos três modelos,
BPB, agendador de LR, grupos do AdamW e janelas de dados.

Testes que precisam de arquivos externos são pulados se eles não existirem:
  UFCG_TOKENIZADOR=<corpus>/tokenizer_16k/tokenizer.json   -> contagem de bytes e tokenização
  UFCG_CKPT_DIR=<pasta com os .pt>                          -> carga dos checkpoints do Colab e contagem de parâmetros
"""
import json, math, os, sys
import numpy as np
import torch
import torch.nn as nn

import gpt_pt as G
import treino as T
from evaluate import carregar_modelo

AQUI = os.path.dirname(os.path.abspath(__file__))
PEQUENO = {"vocab_size": 50, "context_length": 16, "emb_dim": 32, "n_heads": 4, "n_layers": 2, "drop_rate": 0.0,
           "qkv_bias": False, "attn_impl": "sdpa", "n_experts": 8, "top_k": 2, "expert_hidden": 24}

class Pular(Exception): pass

def cfg_exp(nome):
    """Configuração completa de um experimento: GPT_CONFIG + 'cfg' do JSON (como treino.treinar faz)."""
    with open(os.path.join(AQUI, "configs", f"{nome}.json")) as f:
        c = json.load(f)
    return c["modelo"], {**G.GPT_CONFIG, **c.get("cfg", {}), "attn_impl": "sdpa"}

# ----------------------------------------------------------------------------- atenção
def teste_sdpa_igual_ao_manual():
    torch.manual_seed(0)
    a_s = G.Atencao({**PEQUENO, "attn_impl": "sdpa"}).eval()
    a_m = G.Atencao({**PEQUENO, "attn_impl": "manual"}).eval()
    a_m.load_state_dict(a_s.state_dict())
    x = torch.randn(2, 16, 32)
    torch.testing.assert_close(a_s(x), a_m(x), atol=1e-5, rtol=1e-4)
    x2 = x.clone(); x2[:, -1] += 1.0                       # mexer no último token não pode alterar os anteriores
    torch.testing.assert_close(a_s(x2)[:, :-1], a_s(x)[:, :-1])

# ----------------------------------------------------------------------------- MoE
def teste_moe_formas_top2_e_gradientes():
    torch.manual_seed(0)
    moe = G.MoEFFN(PEQUENO)
    x = torch.randn(4, 16, 32)
    saida, aux = moe(x)
    assert saida.shape == x.shape and aux.ndim == 0
    moe.registrar = True; moe.eval(); moe(x); moe.train()
    assert moe.cont.sum() == 4 * 16 * 2                    # 2 atribuições por token
    (saida.pow(2).mean() + aux).backward()
    assert moe.router.weight.grad.abs().sum() > 0
    topi = torch.softmax(moe.router(x.reshape(-1, 32)), -1).topk(2, -1).indices
    assert (topi[:, 0] != topi[:, 1]).all()                # os dois especialistas de cada token são distintos
    usados = set(topi.unique().tolist())
    com_grad = {e for e in range(8) if moe.fc1[e].weight.grad is not None and moe.fc1[e].weight.grad.abs().sum() > 0}
    assert usados == com_grad, (usados, com_grad)          # gradiente só nos especialistas que receberam tokens

def teste_moe_um_especialista_e_o_ffn_denso():
    torch.manual_seed(0)
    cfg = {**PEQUENO, "n_experts": 1, "top_k": 1}
    moe = G.MoEFFN(cfg)
    x = torch.randn(2, 16, 32)
    saida, _ = moe(x)
    esperado = moe.fc2[0](moe.act(moe.fc1[0](x)))          # peso do roteamento renormalizado = 1
    torch.testing.assert_close(saida, esperado, atol=1e-6, rtol=1e-5)

def teste_moe_loss_auxiliar():
    torch.manual_seed(0)
    moe = G.MoEFFN(PEQUENO)
    x = torch.randn(4, 16, 32)
    with torch.no_grad():
        moe.router.weight.zero_()                          # P_i = 1/E e f soma 1  ->  E·Σ f_i·P_i = 1
        _, aux = moe(x)
    torch.testing.assert_close(aux, torch.tensor(1.0))
    with torch.no_grad():                                  # colapso: roteador manda tudo para os mesmos 2 especialistas
        moe.router.weight[:2] = 50.0 * torch.sign(x.mean((0, 1)))
        x_pos = x.abs()
        _, aux_colapso = moe(x_pos)
    assert aux_colapso > 3.0, aux_colapso                  # teto com top-2 de 8 é 4 (f=0,5 nos dois, P≈0,5 nos dois)

def teste_moe_treino_devolve_aux_e_avaliacao_so_logits():
    torch.manual_seed(0)
    m = G.GPTMoE(PEQUENO)
    idx = torch.randint(0, 50, (2, 16))
    m.train(); out = m(idx)
    assert isinstance(out, tuple) and out[0].shape == (2, 16, 50)
    m.eval(); assert m(idx).shape == (2, 16, 50)

def teste_contagem_de_parametros_e_orcamento():
    esperado = {                                            # (total, ativos por token), valores do artigo
        "t1_vanilla": (11_414_016, 11_414_016),
        "t2_moe_ativo": (17.73e6, 11.42e6),
        "t3_moe_total": (11.43e6, 9.85e6),
        "t4_rope": (11.35e6, 11.35e6),
    }
    totais = {}
    for exp, (tot, ativ) in esperado.items():
        tipo, cfg = cfg_exp(exp)
        m = G.MODELOS[tipo](cfg)
        total, ativos, _ = G.contar_params(m)
        totais[exp] = total
        tol = 0 if exp == "t1_vanilla" else 0.006e6        # arredondamento em 2 casas (milhões)
        assert abs(total - tot) <= tol and abs(ativos - ativ) <= max(tol, 0.006e6), (exp, total, ativos)
    assert abs(totais["t3_moe_total"] - totais["t1_vanilla"]) < 30_000      # MoE-T: totais ≈ vanilla
    _, ativos2, _ = G.contar_params(G.GPTMoE(cfg_exp("t2_moe_ativo")[1]))
    assert abs(ativos2 - totais["t1_vanilla"]) < 30_000                     # MoE-A: ativos ≈ vanilla

# ----------------------------------------------------------------------------- RoPE
def teste_rope_rotacao():
    cos, sin = G.compute_rope_params(8, context_length=32)
    x = torch.randn(2, 4, 32, 8)
    y = G.apply_rope(x, cos, sin)
    torch.testing.assert_close(y[:, :, 0], x[:, :, 0])                      # posição 0: ângulo 0, identidade
    torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1), atol=1e-5, rtol=1e-5)   # rotação preserva a norma

def teste_rope_depende_so_da_posicao_relativa():
    cos, sin = G.compute_rope_params(8, context_length=64)
    q, k = torch.randn(8), torch.randn(8)
    def rot(v, pos):
        x = v.expand(1, 1, pos + 1, 8).contiguous()
        return G.apply_rope(x, cos, sin)[0, 0, pos]
    a = rot(q, 10) @ rot(k, 7)                                              # distância 3
    b = rot(q, 40) @ rot(k, 37)                                             # distância 3, posições absolutas outras
    c = rot(q, 40) @ rot(k, 30)                                             # distância 10
    torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
    assert abs(a - c) > 1e-3

def teste_rope_sem_pos_emb_e_extrapola_contexto():
    torch.manual_seed(0)
    rope, van = G.GPTRoPE(PEQUENO).eval(), G.GPT(PEQUENO).eval()
    assert not hasattr(rope, "pos_emb")
    assert G.n_params(rope) == G.n_params(van) - PEQUENO["context_length"] * PEQUENO["emb_dim"]
    longo = torch.randint(0, 50, (1, 4 * PEQUENO["context_length"]))
    assert rope(longo).shape == (1, 64, 50)                                 # RoPE aceita mais que o contexto de treino
    try:
        van(longo); raise AssertionError("vanilla deveria falhar além do contexto")
    except IndexError:
        pass                                                                # como diz o artigo

# ----------------------------------------------------------------------------- todos os modelos
def teste_causalidade_dos_tres_modelos():
    torch.manual_seed(0)
    idx = torch.randint(0, 50, (2, 16)); idx2 = idx.clone(); idx2[:, -1] = (idx2[:, -1] + 1) % 50
    for nome, cls in G.MODELOS.items():
        m = cls(PEQUENO).eval()
        with torch.no_grad():
            torch.testing.assert_close(m(idx)[:, :-1], m(idx2)[:, :-1], atol=1e-5, rtol=1e-5, msg=lambda s: f"{nome}: {s}")

def teste_tipo_do_estado():
    for nome, cls in G.MODELOS.items():
        assert G.tipo_do_estado(cls(PEQUENO).state_dict()) == nome

def teste_inicializacao_reprodutivel_com_a_mesma_semente():
    torch.manual_seed(123); a = G.GPT(PEQUENO)
    torch.manual_seed(123); b = G.GPT(PEQUENO)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))

# ----------------------------------------------------------------------------- métricas e dados
class _Uniforme(nn.Module):
    """Modelo que dá logits zero: perplexidade = V e loss = ln V."""
    def __init__(self, V): super().__init__(); self.V = V; self.p = nn.Parameter(torch.zeros(1))
    def forward(self, x): return torch.zeros(*x.shape, self.V) + self.p

def teste_bpb_de_um_modelo_uniforme():
    V = 50
    ids = np.random.default_rng(0).integers(0, V, 16 * 8 + 1).astype(np.uint16)
    loader = G.criar_dataloader(ids, 4, 16, 16, shuffle=False, drop_last=False, num_workers=0)
    bytes_tok = torch.full((V,), 2)                                         # 2 bytes por token
    r = G.avaliar(_Uniforme(V), loader, bytes_tok)
    assert abs(r["loss"] - math.log(V)) < 1e-6 and abs(r["ppl"] - V) < 1e-4
    assert r["tokens"] == 16 * 8 and r["bytes"] == 2 * 16 * 8
    assert abs(r["bpb"] - math.log(V) / (2 * math.log(2))) < 1e-6           # BPB = loss / (ln2 · bytes/token)

def teste_janelas_alvo_deslocado_e_sem_sobreposicao():
    ids = np.arange(100, dtype=np.uint16)
    ds = G.GPTDatasetTokens(ids, 16, 16)
    x, y = ds[2]
    assert torch.equal(y[:-1], x[1:]) and x[0] == 32 and y[-1] == 48
    assert len(ds) == len(range(0, 100 - 16, 16))

def teste_ordem_dos_dados_e_retomada_exata():
    ids = np.arange(5000, dtype=np.uint16)
    a = [x for x, _ in G.lotes_da_epoca(ids, 0, batch_size=4, ctx=16)]
    b = [x for x, _ in G.lotes_da_epoca(ids, 0, batch_size=4, ctx=16)]
    assert all(torch.equal(u, v) for u, v in zip(a, b))                     # mesma semente, mesma ordem
    c = [x for x, _ in G.lotes_da_epoca(ids, 0, pular=3, batch_size=4, ctx=16)]
    assert torch.equal(c[0], a[3])                                          # pular N lotes = retomar do lote N
    d = next(iter(G.lotes_da_epoca(ids, 1, batch_size=4, ctx=16)))[0]
    assert not torch.equal(d, a[0])                                         # outra época, outra ordem

def teste_tokenizador_e_bytes():
    caminho = os.environ.get("UFCG_TOKENIZADOR")
    if not caminho or not os.path.exists(caminho): raise Pular("defina UFCG_TOKENIZADOR")
    tok = G.TokenizadorUFCG(caminho)
    bpt = G.tabela_bytes_por_token(tok)
    texto = "Este trabalho tem como objetivo avaliação, ação e não."
    ids = tok.encode(texto)
    assert int(bpt[ids].sum()) == len(texto.encode("utf-8"))                # soma dos bytes dos tokens = bytes UTF-8 do texto
    assert bpt[tok.eot_id] == 1
    docs = G.tokenizar_texto(f"um{G.SEP}dois{G.SEP}três", tok)
    assert (docs == tok.eot_id).sum() == 3 and docs[-1] == tok.eot_id       # cada documento termina em <|endoftext|>

# ----------------------------------------------------------------------------- treino
def teste_agendador_de_lr():
    total, warm, lr = 1675, 100, 2e-3
    f = lambda p: T.lr_no_passo(p, total, lr, warm)
    assert abs(f(0) - 3e-5) < 1e-12 and abs(f(warm) - lr) < 1e-12
    assert abs(f(total) - 1e-6) < 1e-9
    assert all(f(p) < f(p + 1) for p in range(warm - 1))                    # sobe no warmup
    assert all(f(p) >= f(p + 1) for p in range(warm, total))                # cai no cosseno
    assert abs(f((warm + total) // 2) - (lr + 1e-6) / 2) < 1e-5            # meio do cosseno ≈ média

def teste_adamw_decai_so_matrizes():
    m = G.GPT(PEQUENO)
    opt = T.criar_otimizador(m, 1e-3, 0.1)
    com, sem = opt.param_groups
    assert com["weight_decay"] == 0.1 and sem["weight_decay"] == 0.0
    assert all(p.ndim >= 2 for p in com["params"]) and all(p.ndim < 2 for p in sem["params"])
    assert len(com["params"]) + len(sem["params"]) == len(list(m.parameters()))   # embeddings (ndim 2) entram no decay

def teste_um_passo_de_treino_reduz_a_loss():
    torch.manual_seed(0)
    m = G.GPT(PEQUENO); opt = T.criar_otimizador(m, 3e-3)
    x = torch.randint(0, 50, (8, 16)); y = torch.roll(x, -1, 1)
    perdas = []
    for _ in range(30):
        loss = torch.nn.functional.cross_entropy(m(x).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward(); opt.step(); perdas.append(loss.item())
    assert perdas[-1] < perdas[0] - 0.5, perdas

# ----------------------------------------------------------------------------- checkpoints do Colab (opcional)
def teste_checkpoints_carregam_sem_conversao():
    pasta = os.environ.get("UFCG_CKPT_DIR")
    if not pasta or not os.path.isdir(pasta): raise Pular("defina UFCG_CKPT_DIR")
    for exp in ("t1_vanilla", "t2_moe_ativo", "t3_moe_total", "t4_rope"):
        caminho = os.path.join(pasta, f"{exp}.pt")
        if not os.path.exists(caminho): continue
        modelo, cfg, tipo, passo = carregar_modelo(caminho)
        assert tipo == cfg_exp(exp)[0] and passo == 1675, (exp, tipo, passo)
        assert G.n_params(modelo) == G.n_params(G.MODELOS[tipo](cfg_exp(exp)[1]))

# ----------------------------------------------------------------------------- execução
def main():
    testes = [(n, f) for n, f in sorted(globals().items()) if n.startswith("teste_") and callable(f)]
    falhas = 0
    for nome, f in testes:
        try:
            f(); print(f"OK     {nome}")
        except Pular as e:
            print(f"PULADO {nome} ({e})")
        except Exception as e:
            falhas += 1; print(f"FALHOU {nome}: {type(e).__name__}: {e}")
    print(f"\n{len(testes) - falhas}/{len(testes)} testes passaram (ou foram pulados)")
    sys.exit(1 if falhas else 0)

# pytest coleta funções test_*: expõe os mesmos testes com esse prefixo
for _n in [n for n in list(globals()) if n.startswith("teste_")]:
    def _envolver(f):
        def t():
            try: f()
            except Pular as e:
                import pytest; pytest.skip(str(e))
        t.__name__ = f.__name__.replace("teste_", "test_", 1)
        return t
    globals()[_n.replace("teste_", "test_", 1)] = _envolver(globals()[_n])

if __name__ == "__main__":
    main()
