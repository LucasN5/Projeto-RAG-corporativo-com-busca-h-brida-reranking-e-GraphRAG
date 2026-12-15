---
name: nova-variante-retrieval
description: Use ao adicionar ou alterar um componente de retrieval (dense, sparse/BM25, fusion/RRF, rerank, graph) ou um prompt de geração. Garante interface comum, config centralizada, testes e medição antes → depois com evals.run.
---

# Nova variante de retrieval (ou mudança de prompt)

Siga os passos em ordem. Se algum falhar, pare e avise o usuário; não pule etapas.

## 1. Pré-condições

- Confirme que a fase anterior do roadmap (CLAUDE.md) já foi medida: deve existir um
  resultado em `evals/results/` gerado **antes** desta mudança. Sem baseline, pare e
  proponha rodar `uv run python -m evals.run` primeiro.
- Anote as métricas do resultado mais recente: recall@5, recall@10, MRR, faithfulness,
  answer relevancy. Elas são o "antes".

## 2. Implementação

- Arquivo em `src/retrieval/<nome>.py` (ou `src/generation/` para prompts).
- Implemente a interface comum: `retrieve(query: str, k: int) -> list[ScoredChunk]`.
  A variante deve poder ser trocada nas evals sem mudar quem a chama.
- Todo parâmetro novo (k, pesos de fusão, constante do RRF, modelo, limites de tokens)
  vai em `src/config.py`. Nada de número mágico no módulo.
- Chamadas a LLM ou embeddings passam por `src/costs.py` (orçamento e ledger).
- Dependência nova: `uv add <pacote>` e diga ao usuário por que ela é necessária.

## 3. Testes e qualidade

- Crie `tests/retrieval/test_<nome>.py` espelhando o módulo. Testes não chamam APIs
  pagas: use fakes ou fixtures locais.
- Rode e deixe tudo verde:

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run pytest
```

## 4. Medição

- Antes de rodar, mostre ao usuário o gasto acumulado (`data/cost_ledger.jsonl`) e o
  teto. Se a execução puder estourar `budget_per_run_usd` ou `budget_total_usd`, pare e
  peça para aumentar o limite; nunca contorne `BudgetExceededError`.
- Rode `uv run python -m evals.run` com a variante nova e compare com o "antes".
- Se a variante piorar as métricas, informe o usuário antes de commitar e discuta se
  vale manter (ex.: ganho em recall com custo de latência).

## 5. Commit

Conventional Commits, com as métricas no corpo (formato antes → depois):

```
feat(retrieval): add BM25 sparse retriever

recall@5: 0.62 → 0.71 | recall@10: 0.75 → 0.82 | MRR: 0.55 → 0.63
faithfulness: 0.88 → 0.89 | answer relevancy: 0.81 → 0.83
eval: evals/results/<arquivo>.json
```

Commite também o JSON novo de `evals/results/`.
