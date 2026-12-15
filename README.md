# Atividade 1 (pós) — GPT-2 do zero em português: pipeline otimizado, MoE e RoPE

Corpus: introduções de trabalhos acadêmicos da UFCG (27.451.491 tokens de treino, 1.576.142 de validação), BPE de 16 mil tokens.
Modelo base: 4 camadas, 4 cabeças, embedding 256, contexto 256 (11.414.016 parâmetros).
Artigo: `artigo.pdf`.

**Todos os números abaixo vêm das execuções no Colab (GPU T4) do notebook `atividade1_pos_v3.ipynb`** 
O código desta pasta é a versão em scripts do mesmo procedimento. Os logs e os CSVs dessas execuções estão em `logs/` e `resultados/`.

## Reproduzir (um comando por experimento)

```bash
pip install -r requirements.txt
# <corpus> = pasta com train.txt, val.txt e tokenizer_16k/   |   <saida> = onde ficam checkpoints, logs e resultados.json
python treino.py --exp sweep_lr_0.002      --dados <corpus> --saida <saida>   # busca de LR: 300 passos (repetir com 0.0003, 0.0006, 0.001)
python treino.py --exp t1_vanilla          --dados <corpus> --saida <saida>   # Treino 1: vanilla + 4 otimizações
python treino.py --exp t2_moe_ativo        --dados <corpus> --saida <saida>   # Treino 2: MoE-A, parâmetros ATIVOS = vanilla
python treino.py --exp t3_moe_total        --dados <corpus> --saida <saida>   # Treino 3: MoE-T, parâmetros TOTAIS = vanilla
python treino.py --exp t4_rope             --dados <corpus> --saida <saida>   # Treino 4: RoPE no lugar de pos_emb
python treino.py --exp x_vanilla_seed124   --dados <corpus> --saida <saida>   # ruído entre sementes
python treino.py --exp x_moe_ativo_sem_aux --dados <corpus> --saida <saida>   # MoE-A sem loss de balanceamento
python treino.py --exp bench_A_baseline    --dados <corpus> --saida <saida>   # benchmark de 200 passos (A..E, otimizações cumulativas)
python treino.py --exp bench2_moe_ativo_eager --dados <corpus> --saida <saida> # benchmark MoE × vanilla na mesma sessão (bench_moe_*, bench2_*)
python treino.py --exp bench3_rope_compile --dados <corpus> --saida <saida>   # benchmark RoPE × vanilla na mesma sessão (bench3_*)
python evaluate.py --ckpt <saida>/t4_rope.pt --texto <corpus>/val.txt --tokenizador <corpus>/tokenizer_16k/tokenizer.json
python evaluate.py --ckpt <saida>/t4_rope.pt --texto <corpus>/val.txt --tokenizador <corpus>/tokenizer_16k/tokenizer.json --contexto 1024  # extrapolação
python analise_moe.py --ckpt <saida>/t2_moe_ativo.pt --texto <corpus>/val.txt --tokenizador <corpus>/tokenizer_16k/tokenizer.json \
       --parquet <corpus>/val.parquet --carga <saida>/logs/t2_moe_ativo_carga.jsonl --saida analise/t2_moe_ativo   # seção 2.8: tipo de token e centro (CPU, ~3 min)
python tests.py                                                   # 20 testes unitários em CPU (opcional: UFCG_TOKENIZADOR=... UFCG_CKPT_DIR=...)
```

Os experimentos `t*`, `x_*` e `sweep_*` rodam numa GPU (T4: ~4 a 6 min por época; em CPU levam horas). `evaluate.py` roda em CPU.

- `configs/<exp>.json`: configuração de cada experimento. Comuns a todos os treinos: **LR máximo 2e-3** (o melhor da busca de 300 passos; é o limite superior da grade), warmup linear de 100 passos a partir de 3e-5, cosseno até 1e-6, AdamW com betas padrão (0,9; 0,999), weight decay 0,1 só em matrizes (`ndim ≥ 2`), clipping 1,0 **a partir do fim do warmup**, batch 64×256, 1 época = 1.675 passos, semente 123, fp16 + SDPA + AdamW fused + `torch.compile` (exceto `x_vanilla_seed124`, sem compile). Pesos com a inicialização padrão do PyTorch (sem N(0; 0,02)). MoE: 8 especialistas, top-2, loss auxiliar de balanceamento (Switch) com coeficiente 0,01.
- `treino.py` retoma sozinho do último checkpoint (a cada 500 passos) e grava `<saida>/logs/<exp>.csv` (loss, LR, norma do gradiente, tokens/s, memória, tempo), `<saida>/logs/<exp>_carga.jsonl` (carga por especialista a cada validação, só MoE) e `<saida>/resultados.json`.
- `evaluate.py` recebe um texto e devolve loss, perplexidade e **BPB**; `--contexto L` usa janelas de L tokens (só o RoPE aceita L > 256). Carrega os `.pt` do Colab sem conversão. Documentos são separados por uma linha `<|endoftext|>`, como em `train.txt`/`val.txt`; cada documento termina em `<|endoftext|>`, que conta 1 byte.
- `gpt_pt.py`: modelos (`GPT`, `GPTMoE`, `GPTRoPE`), dados, contagem de bytes, monitoramento do roteamento e métricas.
- `analise_moe.py`: utilização dos especialistas na validação inteira (hook no roteador, `gpt_pt.py` não muda): TV por tipo de token e por centro contra um piso de ruído, tokens característicos por especialista, carga final e figuras. Saídas dos dois MoE em `resultados/analise_moe/`.
- `tests.py`: testes unitários em CPU (atenção SDPA × manual, MoE, RoPE, causalidade, BPB, agendador de LR, AdamW, dados). Com `UFCG_TOKENIZADOR` e `UFCG_CKPT_DIR` também testa a contagem de bytes e a carga dos `.pt` do Colab.
- **Fora destes scripts (só no notebook):** as demais figuras e a loss por posição do RoPE. Os resultados numéricos estão em `resultados/`; as figuras (PNG) ficam no Drive, em `Atividade1_checkpoints_v3/`.

## Logs e resultados incluídos

| Arquivo | Conteúdo |
|---|---|
| `logs/<exp>.csv` | curva de cada treino (`t1_vanilla`, `t2_moe_ativo`, `t3_moe_total`, `t4_rope`, `x_vanilla_seed124`, `x_moe_ativo_sem_aux`) |
| `logs/<exp>_carga.jsonl` | carga por especialista e camada a cada 10% do treino (MoE) |
| `resultados/resultados.json` | resumo final de cada treino (loss, ppl, BPB, tokens/s, memória, tempo, parâmetros) |
| `resultados/benchmark_otimizacoes.csv` | benchmark A–E (Tabela 1 do artigo) |
| `resultados/benchmark_mesma_sessao.csv`, `benchmark_rope_mesma_sessao.csv` | MoE × vanilla e RoPE × vanilla na mesma sessão |
| `resultados/comparacao_t1_t2_t3.csv`, `comparacao_t1_t4.csv`, `extrapolacao_rope.csv` | tabelas de comparação |
| `resultados/hashes_checkpoints.csv` | SHA-256 de todos os checkpoints |
| `resultados/analise_moe/<exp>/` | saída de `analise_moe.py` (`tv_tipo.csv`, `tv_centro.csv`, `tokens_por_especialista.csv`, `carga_final.csv`, PNGs); `<exp>.txt` é o resumo impresso |

Não há log do sweep de LR em arquivo: o resultado (`lr=0,0003 → 6,774`, `0,0006 → 6,407`, `0,001 → 6,151`, `0,002 → 5,825`, val loss após 300 passos) está só na saída do notebook (célula 41), e o resumo de cada configuração fica em `resultados.json` quando se roda `treino.py --exp sweep_lr_*`.

## Resultados (validação, 1 execução por modelo, semente 123, mesma sessão do Colab)

| Modelo | params totais / ativos | val loss | ppl | **BPB** | tokens/s (treino) | pico de memória | tempo |
|---|---|---|---|---|---|---|---|
| Treino 1: vanilla otimizado | 11,41 M / 11,41 M | 4,3304 | 75,98 | **1,2491** | 166,3 mil | 4,48 GB | 214,5 s |
| Treino 2: MoE-A (ativos = vanilla) | 17,73 M / 11,42 M | 4,2392 | 69,35 | **1,2227** | 110,1 mil | 6,15 GB | 334,0 s |
| Treino 3: MoE-T (totais = vanilla) | 11,43 M / 9,85 M | 4,3685 | 78,93 | **1,2600** | 117,1 mil | 6,02 GB | 320,6 s |
| Treino 4: RoPE | 11,35 M / 11,35 M | **4,0253** | 56,00 | **1,1610** | 162,8 mil | 4,90 GB | 251,8 s |
| Ruído: vanilla, semente 124 | 11,41 M | 4,3116 | 74,56 | 1,2436 | 154,9 mil | 6,11 GB | 226,6 s |
| MoE-A sem loss de balanceamento | 17,73 M / 11,42 M | 4,2680 | 71,38 | 1,2310 | 105,3 mil | 6,46 GB | 345,1 s |

Ruído de referência: 0,0188 na val loss entre sementes (um único par, 123 × 124).
O pico de memória durante o treino inclui objetos que ficaram alocados na GPU entre execuções; não é comparável entre linhas. O tokens/s só é comparável dentro da mesma sessão.

**Benchmark das otimizações (200 passos, T4, `resultados/benchmark_otimizacoes.csv`):** baseline 64,6 mil tok/s (5.995 MB) → +SDPA 67,7 mil (5.419 MB) → +fp16 154,4 mil (4.477 MB) → +AdamW fused 161,3 mil → +`torch.compile` 174,8 mil (2,71× o baseline; o benchmark de 200 passos passa de 20,5 s para 51,9 s por causa da compilação). FlashAttention não existe na T4 (sm75): o SDPA usa o kernel memory-efficient.

**Mesma sessão (200 passos):** o MoE-A e o MoE-T são 36,0% e 32,9% mais lentos que o vanilla compilado (31,4% e 28,0% contra o vanilla eager). O RoPE perde 2,8% de tokens/s com compile e 13,8% em eager, e usa ~+1,5% de memória líquida.

**Extrapolação do RoPE (treinado a 256), BPB:** 1,1610 (256), 1,2555 (512), 1,3703 (1024). Loss média por posição: 4,018 (0–255), 4,681 (256–511), 5,152 (512–1023). O vanilla não avalia além de 256 (`IndexError`).

**MoE:** com a loss auxiliar a carga do especialista mais usado fica em 14,0–18,9% por camada no MoE-A e 15,4–16,3% no MoE-T no fim do treino (uniforme = 12,5%), com entropia normalizada de 0,989–0,997 e 0,987–0,993. Sem a loss auxiliar a carga máxima chega a 48,1% na última camada (entropia 0,642).

## Hashes SHA-256 dos checkpoints

Os checkpoints (`.pt`) estão nesta pasta do Google Drive: <https://drive.google.com/drive/folders/1aE-xYvGq4XmzAdq4xQUp76Dy6MtXCCKI?usp=sharing>

Registrados em `resultados/hashes_checkpoints.csv` e conferidos com `sha256sum`:

| Checkpoint | SHA-256 |
|---|---|
| `t1_vanilla.pt` | `6bde21177f9d5d1bddce8718a4fe00d48385f6cf2ccb886e68d3a50ce39cfc27` |
| `t2_moe_ativo.pt` | `cdd02c15bcc319778fd8cef96ae250d7f2da7fa7d709f4163ab3f57d6f9333ab` |
| `t3_moe_total.pt` | `6d905434679111890de9e219722ad3de4a25fb9929309709c9b3c357c6c194d0` |
| `t4_rope.pt` | `d9ee435cd339834635c0ea3fb79a3f63eea631167eaa252c98c6330b216376b2` |
| `x_vanilla_seed124.pt` | `0ab8aefde1c82dbb55852a237e60ce1743fd71dac0a012b9f4391540f1ed7738` |
| `x_moe_ativo_sem_aux.pt` | `4939fcc108402a2c036d38ca3dbb92e9881814957a63928d247741335eb37ff7` |

O BPB de teste será calculado com `evaluate.py` sobre esses checkpoints quando o conjunto for liberado.


