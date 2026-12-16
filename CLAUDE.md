# rag-hibrido

Assistente RAG que responde perguntas sobre documentos corporativos com citações das fontes.
Projeto de portfólio para vaga de AI Engineer: cada técnica nova entra com ganho medido por evals.

## Stack

- Python 3.12, gerenciado com `uv` (nunca `pip install` direto; use `uv add <pacote>`)
- FastAPI + Pydantic v2 (API na porta 8001)
- Qdrant (vetores densos + esparsos, porta 6333)
- Neo4j (GraphRAG, porta 7474/7687) — só a partir da fase 5, que exige codespace de 4 cores (até a fase 4 bastam 2 cores)
- Embeddings via API; reranker cross-encoder local (`BAAI/bge-reranker-base`)
- Testes: `pytest`; lint/format: `ruff`; tipos: `mypy`
- Serviços sobem com `docker compose`
- Tracing: OpenTelemetry (`src/tracing.py`), export OTLP/HTTP opcional (Langfuse no compose integrado)

## Comandos

```bash
uv sync                                  # instala dependências
docker compose up -d                     # sobe Qdrant (e Neo4j)
docker compose --profile app up -d --build  # + ingestão e API em containers (fase 7)
uv run python -m src.ingest data/raw     # ingere documentos (incremental; --recreate refaz tudo)
uv run python -m src.ingest.build_graph data/raw  # extrai entidades/relações (cache) e carrega o Neo4j
uv run uvicorn src.api.main:app --reload --port 8001
uv run pytest                            # testes
uv run ruff check . && uv run ruff format .
uv run mypy src
uv run python -m evals.run               # roda evals e grava em evals/results/
uv run python -m evals.graph_quality     # qualidade do grafo extraído vs. world.json
uv run python -m evals.gate               # gate da CI: busca vs. eval_gate_min (sem custo)
uv run python -m scripts.export_embedding_cache  # atualiza o cache de embeddings a partir do Qdrant
uv run --with playwright python -m scripts.capture_media  # prints/GIF do README (API e Neo4j no ar)
```

### Subir a stack

- Antes de rodar API, evals com Qdrant ou GraphRAG, confira `docker ps`. Se não houver nada (codespace novo ou Docker limpo), suba do zero, sem custo de API (tudo vem de caches commitados):
  ```bash
  docker compose --profile app up -d --build        # baixa as imagens, faz o build da API (modelo de ~1,1 GB), rag-ingest repopula o Qdrant
  uv run python -m src.ingest.build_graph data/raw  # só para o GraphRAG: carrega o Neo4j a partir da extração em cache
  ```
  A primeira subida leva alguns minutos; avise o usuário.
- Sem `--profile app`, sobem só `rag-qdrant` e `rag-neo4j` (desenvolvimento com uvicorn). O `down` também precisa de `--profile app` para parar `rag-api`.
- Disco cheio (32 GB no codespace): `docker builder prune -f`.

## Estrutura

```
src/
  ingest/       parsing, chunking, metadados, indexação
  retrieval/    dense.py, sparse.py, fusion.py (RRF), rerank.py, graph.py
  generation/   montagem de contexto (prompts) e chamada ao LLM
  api/          FastAPI: main.py, schemas.py, routes/
  config.py     settings via pydantic-settings (lê variáveis de ambiente)
  costs.py      registro de custo e limites de orçamento
evals/
  golden.jsonl  gerado por scripts/generate_golden.py (question, expected_answer, expected_doc_ids, type)
  run.py        métricas de retrieval e geração
  results/      um JSON por execução (commitar)
data/
  world.json    mundo fictício (empresa, pessoas, fornecedores, contratos, políticas, reuniões)
  raw/          documentos gerados a partir do world.json (não commitar se forem grandes)
scripts/
  world_schema.py     validação Pydantic do world.json
  generate_docs.py    gera documentos via LLM a partir do world.json
  generate_golden.py  gera evals/golden.jsonl a partir do world.json
  check_docs.py       confere fatos dos documentos contra o world.json
tests/          espelha a estrutura de src/
```

## Roadmap (fases)

0. Dados mockados: `world.json`, documentos gerados e golden dataset (~30 perguntas)
1. Ingestão + busca densa + `/ask` ponta a ponta
2. `evals/run.py` sobre o golden dataset → baseline
3. BM25/sparse + fusão RRF
4. Reranking (top-50 → top-5)
5. GraphRAG (extração de entidades/relações com structured output → Neo4j)
6. CI no GitHub Actions: ruff, mypy, pytest, evals com limiar mínimo
7. Integração: `Dockerfile` (sobe só com variáveis de ambiente; modelo do reranker na imagem
   ou em volume; `data/cost_ledger.jsonl` em volume para o teto de orçamento valer entre
   reinícios), `GET /health` → `{"status": "ok"}` sem depender do Neo4j, serviço de ingestão
   para popular o Qdrant, e propagação do header `traceparent` (W3C) para o Langfuse

Não pular fases. Não começar uma fase sem a anterior medida.

## Integração futura (Projetos 2 e 3)

Este serviço será consumido pelo Projeto 3 (sistema multiagente) como tool de consulta aos
documentos corporativos, ao lado do Projeto 2 (servidor MCP SQL), num docker-compose
integrado com tracing Langfuse entre serviços.

- O contrato do `/ask` é público: não renomear nem remover campos (acrescentar campo opcional
  pode). Mudança incompatível só em `/v2/ask`, mantendo a anterior. Os erros fazem parte do
  contrato: 429 (orçamento esgotado) e 503 com `Retry-After` (limite da API de embeddings).
- Endereços (Qdrant, Neo4j) só via `src/config.py`/variáveis de ambiente (ex.: `QDRANT_URL=http://rag-qdrant:6333`).
  A porta da API vem de `PORT` no comando do container.
- Serviços e volumes do compose levam o prefixo `rag-`/`rag_` (`rag-api`, `rag-ingest`, `rag-qdrant`, `rag-neo4j`): no compose integrado (`include:`) os três projetos dividem o mesmo espaço de nomes.

## Chaves e custos

- A chave da API Anthropic do projeto fica no secret `RAG_ANTHROPIC_API_KEY`. **Nunca use nem crie a variável `ANTHROPIC_API_KEY`**: o Claude Code a usaria no lugar da assinatura e passaria a gastar créditos da API.
- O cliente recebe a chave explicitamente: `Anthropic(api_key=settings.rag_anthropic_api_key)`. Nunca dependa da leitura automática de `ANTHROPIC_API_KEY` pelo SDK.
- A API é paga com créditos pré-pagos, separados da assinatura Claude. Todo código que chama LLM ou embeddings passa pelo controle de custo abaixo.
- Limites (em `src/config.py`, sobrescrevíveis por variável de ambiente):
  - `budget_total_usd = 0.60`: teto acumulado deste projeto. O crédito da API (US$ 5,00) é dividido entre os três projetos; a fatia deste é o gasto até a fase 7 (~US$ 0,40) mais US$ 0,20 para as chamadas do Projeto 3 ao `/ask`.
  - `budget_per_run_usd = 0.20`: teto por execução de script (`generate_docs`, `generate_golden`, `evals.run`, ingestão) e por requisição da API.
  - O teto só soma o ledger deste repositório: **não protege a conta inteira**. Os Projetos 2 e 3 têm tetos próprios, que somados a este devem caber nos US$ 5,00.
  - Uma rodada completa de `evals.run` custa ~US$ 0,02 (cabem ~10 na margem); um `/ask`, ~US$ 0,0004.
- Controle em `src/costs.py`: calcula custo de cada chamada pelo `usage` da resposta (tokens de entrada/saída × preço do modelo em config) e registra em `data/cost_ledger.jsonl` (data, script, modelo, tokens, custo).
- Antes de cada chamada, verificar o acumulado; se a próxima chamada estimada ultrapassar qualquer limite, parar com erro `BudgetExceededError` mostrando gasto atual e limite. Nunca contornar o limite: pedir ao usuário para aumentá-lo.
- Scripts imprimem ao final: custo da execução e acumulado vs. teto.
- Usar o modelo mais barato que resolve: Haiku para gerar documentos, extração e LLM-as-judge; modelo maior só onde as evals mostrarem ganho.

## Regras

- Toda mudança em retrieval ou prompt: rodar `evals.run` e citar as métricas (antes → depois) na mensagem de commit ou PR.
- Métricas de retrieval: recall@5, recall@10, MRR. Geração: faithfulness, answer relevancy (RAGAS ou LLM-as-judge).
- Contrato do `/ask`, validado por Pydantic. Entrada: `question: str`, `k: int = 5`. Saída: `answer: str`, `citations: list[Citation]` (`doc_id: str`, `snippet: str`), `confidence: float`. Sem citação válida = não responder.
- No texto de `answer`, citações no formato `[doc_id]`; todo `doc_id` citado deve existir nos chunks recuperados.
- Nomes de campos, variáveis e código em inglês; textos dos documentos e respostas em português.
- Cada componente de retrieval implementa a mesma interface (`retrieve(query, k) -> list[ScoredChunk]`) para trocar variantes nas evals.
- Configuração só via `src/config.py`; nada de valor mágico espalhado (k, modelos, limites de tokens).
- Segredos só por variável de ambiente (Codespaces secrets: `RAG_ANTHROPIC_API_KEY` e `EMBEDDINGS_API_KEY`). Nunca commitar `.env` nem chaves.
- Funções pequenas, com type hints. Teste junto de cada módulo novo.
- Commits pequenos, mensagens no padrão Conventional Commits.
- Não adicionar dependência nova sem dizer por quê.
