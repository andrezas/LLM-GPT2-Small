"""Modelos (vanilla, MoE, RoPE), dados e métricas da Atividade 1 (GPT-2 do zero em português).
Código extraído do notebook executado no Colab (atividade1_pos_v3.ipynb): mesmos modelos, nomes de pesos e inicialização padrão do PyTorch
(sem N(0,0.02)), para que os checkpoints do notebook carreguem aqui sem conversão."""
import math, os, time
from itertools import islice
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEP = "\n<|endoftext|>\n"          # separador de documentos nos .txt

GPT_CONFIG = {"vocab_size": 16000, "context_length": 256, "emb_dim": 256, "n_heads": 4, "n_layers": 4,
              "drop_rate": 0.1, "qkv_bias": False}
BATCH_SIZE = 64
PROMPTS = ["Nos últimos anos,", "Este trabalho tem como objetivo", "No contexto brasileiro,"]

# ----------------------------------------------------------------------------- tokenizador e bytes
class TokenizadorUFCG:
    """Envolve o tokenizador da Hugging Face com a interface do tiktoken usada no livro."""
    def __init__(self, caminho):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(caminho)
        self.eot_id = self.tok.token_to_id("<|endoftext|>")
        self.n_vocab = self.tok.get_vocab_size()
    def encode(self, texto): return self.tok.encode(texto).ids
    def encode_batch(self, textos): return [e.ids for e in self.tok.encode_batch(textos)]
    def decode(self, ids): return self.tok.decode(list(ids), skip_special_tokens=False)

def _bytes_para_unicode():
    # alfabeto do GPT-2 (ByteLevel): cada byte 0-255 vira um caractere imprimível distinto
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))

def tabela_bytes_por_token(tok):
    """Bytes UTF-8 de cada token (1 caractere do alfabeto byte-level = 1 byte); <|endoftext|> conta 1 byte ("\\n")."""
    tabela = torch.zeros(tok.n_vocab, dtype=torch.long)
    for s, i in tok.tok.get_vocab().items():
        tabela[i] = 1 if s == "<|endoftext|>" else len(s)
    return tabela

def tokenizar_texto(texto, tok):
    """Documentos separados por SEP (ou o texto inteiro, se não houver separador); cada documento termina em <|endoftext|>."""
    docs = [d for d in texto.split(SEP) if d.strip()]
    pedacos = []
    for i in range(0, len(docs), 1000):
        for ids in tok.encode_batch(docs[i:i + 1000]):
            pedacos.append(np.asarray(ids + [tok.eot_id], dtype=np.uint16))
    return np.concatenate(pedacos)

def pre_tokenizar(dados, nome, tok, cache):
    destino = os.path.join(cache, f"{nome}_ids.npy")
    if os.path.exists(destino):
        return np.load(destino)
    with open(os.path.join(dados, f"{nome}.txt"), encoding="utf-8") as f:
        ids = tokenizar_texto(f.read(), tok)
    os.makedirs(cache, exist_ok=True); np.save(destino, ids)
    return ids

# ----------------------------------------------------------------------------- dados
class GPTDatasetTokens(Dataset):
    """Janelas do livro (cap. 2) recortadas sob demanda de um array de ids pré-tokenizado."""
    def __init__(self, token_ids, max_length, stride):
        self.ids = torch.from_numpy(token_ids.astype(np.int64))
        self.max_length, self.stride = max_length, stride
        self.n = len(range(0, len(token_ids) - max_length, stride))
    def __len__(self): return self.n
    def __getitem__(self, idx):
        i = idx * self.stride
        return self.ids[i:i + self.max_length], self.ids[i + 1:i + self.max_length + 1]

def criar_dataloader(token_ids, batch_size=32, max_length=256, stride=256, shuffle=True, drop_last=True,
                     num_workers=2, seed=123):
    ds = GPTDatasetTokens(token_ids, max_length, stride)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, num_workers=num_workers,
                      pin_memory=(device.type == "cuda"), generator=torch.Generator().manual_seed(seed))

def lotes_da_epoca(train_ids, epoca, pular=0, batch_size=BATCH_SIZE, ctx=256):
    """Lotes de treino da época (semente 123 + época), pulando os já vistos (retomada exata)."""
    return islice(iter(criar_dataloader(train_ids, batch_size, ctx, ctx, seed=123 + epoca)), pular, None)

# ----------------------------------------------------------------------------- modelos
class Atencao(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, self.h = cfg["emb_dim"], cfg["n_heads"]
        assert d % self.h == 0
        self.hd, self.impl, self.drop = d // self.h, cfg.get("attn_impl", "sdpa"), cfg["drop_rate"]
        self.qkv = nn.Linear(d, 3 * d, bias=cfg["qkv_bias"])
        self.proj = nn.Linear(d, d)
        self.attn_drop = nn.Dropout(cfg["drop_rate"])
        if self.impl == "manual":   # máscara causal como no cap. 3
            T = cfg["context_length"]
            self.register_buffer("mask", torch.triu(torch.ones(T, T), diagonal=1).bool(), persistent=False)
    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        if self.impl == "sdpa":
            ctx = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0, is_causal=True)
        else:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
            att = att.masked_fill(self.mask[:T, :T], float("-inf"))
            ctx = self.attn_drop(torch.softmax(att, dim=-1)) @ v
        return self.proj(ctx.transpose(1, 2).reshape(B, T, D))

class FFNDenso(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["emb_dim"]
        self.layers = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))
    def forward(self, x): return self.layers(x)

class Bloco(nn.Module):
    def __init__(self, cfg, ffn_cls=FFNDenso):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(cfg["emb_dim"]), nn.LayerNorm(cfg["emb_dim"])
        self.att, self.ff = Atencao(cfg), ffn_cls(cfg)
        self.drop = nn.Dropout(cfg["drop_rate"])
    def forward(self, x):
        x = x + self.drop(self.att(self.norm1(x)))     # pré-norm + residual (como no livro)
        return x + self.drop(self.ff(self.norm2(x)))

class GPT(nn.Module):
    def __init__(self, cfg, ffn_cls=FFNDenso):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.ModuleList([Bloco(cfg, ffn_cls) for _ in range(cfg["n_layers"])])
        self.final_norm = nn.LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
    def forward(self, idx):
        T = idx.shape[1]
        x = self.drop_emb(self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device)))
        for b in self.trf_blocks:
            x = b(x)
        return self.out_head(self.final_norm(x))

def n_params(m): return sum(p.numel() for p in m.parameters())

# --- MoE (top-k, loss de balanceamento estilo Switch) ---
class MoEFFN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, h = cfg["emb_dim"], cfg["expert_hidden"]
        self.E, self.k = cfg["n_experts"], cfg["top_k"]
        self.router = nn.Linear(d, self.E, bias=False)
        self.fc1 = nn.ModuleList([nn.Linear(d, h) for _ in range(self.E)])
        self.fc2 = nn.ModuleList([nn.Linear(h, d) for _ in range(self.E)])
        self.act = nn.GELU(approximate="tanh")
        self.registrar = False                 # monitoramento do roteamento (só em avaliação)
        self.zerar_registro()
    def zerar_registro(self):
        self.cont = torch.zeros(self.E); self.soma_p = torch.zeros(self.E); self.n_tok = 0
    def forward(self, x):
        B, T, D = x.shape
        xf = x.reshape(-1, D)
        probs = torch.softmax(self.router(xf).float(), dim=-1)          # (N, E), fp32
        topv, topi = probs.topk(self.k, dim=-1)
        topv = topv / topv.sum(-1, keepdim=True)                        # renormaliza os k pesos
        out = torch.zeros_like(xf)
        for e in range(self.E):
            tok, slot = (topi == e).nonzero(as_tuple=True)
            if tok.numel() == 0:
                continue
            y = self.fc2[e](self.act(self.fc1[e](xf[tok])))
            out.index_add_(0, tok, (y * topv[tok, slot].unsqueeze(-1)).to(out.dtype))
        f = F.one_hot(topi, self.E).float().sum(1).mean(0) / self.k     # fração de atribuições (soma 1)
        aux = self.E * (f.detach() * probs.mean(0)).sum()               # Switch: E * sum_i f_i * P_i
        if self.registrar and not self.training:
            with torch.no_grad():
                self.cont += F.one_hot(topi, self.E).sum((0, 1)).float().cpu()
                self.soma_p += probs.sum(0).cpu(); self.n_tok += xf.shape[0]
        return out.view(B, T, D), aux

class BlocoMoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(cfg["emb_dim"]), nn.LayerNorm(cfg["emb_dim"])
        self.att, self.ff = Atencao(cfg), MoEFFN(cfg)
        self.drop = nn.Dropout(cfg["drop_rate"])
    def forward(self, x):
        x = x + self.drop(self.att(self.norm1(x)))
        y, aux = self.ff(self.norm2(x))
        return x + self.drop(y), aux

class GPTMoE(GPT):
    """Treino: devolve (logits, aux médio entre camadas). Avaliação: só logits."""
    def __init__(self, cfg, ffn_cls=None):
        super().__init__(cfg)
        self.trf_blocks = nn.ModuleList([BlocoMoE(cfg) for _ in range(cfg["n_layers"])])
    def forward(self, idx):
        T = idx.shape[1]
        x = self.drop_emb(self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device)))
        aux = 0.0
        for b in self.trf_blocks:
            x, a = b(x); aux = aux + a
        logits = self.out_head(self.final_norm(x))
        return (logits, aux / len(self.trf_blocks)) if self.training else logits

def contar_params(model):
    """(total, ativos por token, params dos especialistas)."""
    total = n_params(model)
    exp = sum(p.numel() for n, p in model.named_parameters() if ".fc1." in n or ".fc2." in n)
    if exp == 0:
        return total, total, 0
    c = model.cfg
    return total, int(total - exp * (1 - c["top_k"] / c["n_experts"])), exp

# --- monitoramento do roteamento (seção 2.4 do notebook) ---
def moes(model): return [b.ff for b in model.trf_blocks]

@torch.no_grad()
def medir_carga(model, loader, max_lotes=20, amp=False):
    """Fração de atribuições de cada especialista, por camada, em max_lotes lotes de validação."""
    model.eval()
    for m in moes(model): m.zerar_registro(); m.registrar = True
    for k, (xb, _) in enumerate(loader):
        if k >= max_lotes: break
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            model(xb.to(device))
    cargas = [(m.cont / m.cont.sum()).tolist() for m in moes(model)]
    for m in moes(model): m.registrar = False
    model.train()
    return cargas

def resumo_carga(c):
    p = torch.tensor(c); H = -(p[p > 0] * p[p > 0].log()).sum() / math.log(len(c))
    return {"carga_max": p.max().item(), "carga_min": p.min().item(), "entropia_norm": H.item()}

# --- RoPE (rotate-half, como no Llama e no livro), sem embedding posicional absoluto ---
def compute_rope_params(head_dim, theta_base=10_000, context_length=4096, dtype=torch.float32, device=None):
    assert head_dim % 2 == 0, "Embedding dimension must be even"
    inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2, dtype=dtype, device=device)[: (head_dim // 2)].float() / head_dim))
    positions = torch.arange(context_length, dtype=dtype, device=device)
    angles = positions.unsqueeze(1) * inv_freq.unsqueeze(0)
    angles = torch.cat([angles, angles], dim=1)
    return torch.cos(angles), torch.sin(angles)

def apply_rope(x, cos, sin):
    batch_size, num_heads, seq_len, head_dim = x.shape
    assert head_dim % 2 == 0, "Head dimension must be even"
    x1 = x[..., : head_dim // 2]
    x2 = x[..., head_dim // 2:]
    cos = cos[:seq_len, :].unsqueeze(0).unsqueeze(0)
    sin = sin[:seq_len, :].unsqueeze(0).unsqueeze(0)
    rotated = torch.cat((-x2, x1), dim=-1)
    x_rotated = (x * cos) + (rotated * sin)
    return x_rotated.to(dtype=x.dtype)

class AtencaoRoPE(Atencao):
    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        cos, sin = compute_rope_params(self.hd, context_length=T, device=x.device)
        q = apply_rope(q, cos, sin)                              # RoPE em Q e K; V intacto
        k = apply_rope(k, cos, sin)
        ctx = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0, is_causal=True)
        return self.proj(ctx.transpose(1, 2).reshape(B, T, D))

class BlocoRoPE(Bloco):
    def __init__(self, cfg, ffn_cls=FFNDenso):
        super().__init__(cfg, ffn_cls)
        self.att = AtencaoRoPE(cfg)

class GPTRoPE(GPT):
    def __init__(self, cfg, ffn_cls=FFNDenso):
        super().__init__(cfg, ffn_cls)
        del self.pos_emb
        self.trf_blocks = nn.ModuleList([BlocoRoPE(cfg, ffn_cls) for _ in range(cfg["n_layers"])])
    def forward(self, idx):
        x = self.drop_emb(self.tok_emb(idx))
        for b in self.trf_blocks:
            x = b(x)
        return self.out_head(self.final_norm(x))

MODELOS = {"vanilla": GPT, "moe": GPTMoE, "rope": GPTRoPE}

def tipo_do_estado(state_dict):
    """Descobre a arquitetura pelo state_dict (os checkpoints do Colab não guardam o nome do tipo)."""
    chaves = " ".join(state_dict.keys())
    if ".router." in chaves: return "moe"
    if "pos_emb.weight" not in state_dict: return "rope"
    return "vanilla"

# ----------------------------------------------------------------------------- métricas
@torch.no_grad()
def avaliar(model, loader, bytes_por_token, amp=False, max_lotes=None):
    """loss média por token, perplexidade e BPB (bytes contados só nos alvos avaliados)."""
    model.eval()
    soma, n_tok, n_bytes = 0.0, 0, 0
    for k, (xb, yb) in enumerate(loader):
        if max_lotes is not None and k >= max_lotes:
            break
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(xb.to(device))
        soma += F.cross_entropy(logits.float().flatten(0, 1), yb.to(device).flatten(), reduction="sum").item()
        n_tok += yb.numel()
        n_bytes += bytes_por_token[yb].sum().item()
    model.train()
    loss = soma / n_tok
    return {"loss": loss, "ppl": math.exp(loss), "bpb": soma / (math.log(2) * n_bytes), "tokens": n_tok, "bytes": n_bytes}
