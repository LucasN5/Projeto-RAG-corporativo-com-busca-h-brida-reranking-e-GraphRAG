# RAG corporativo com busca híbrida, reranking e GraphRAG

[![CI](https://github.com/LucasN5/Projeto-RAG-corporativo-com-busca-h-brida-reranking-e-GraphRAG/actions/workflows/ci.yml/badge.svg)](https://github.com/LucasN5/Projeto-RAG-corporativo-com-busca-h-brida-reranking-e-GraphRAG/actions/workflows/ci.yml)

Assistente que responde perguntas sobre documentos internos de uma empresa, **sempre citando as
fontes**. Se não encontra a resposta nos documentos, ele diz que não encontrou em vez de inventar.

Projeto de portfólio para AI Engineering, construído em fases. **Cada técnica nova só entra com
ganho medido** por um conjunto de avaliações (evals) sobre perguntas com resposta conhecida.

> Os documentos são de uma empresa **fictícia**, a Nexora Logística S.A. (transporte e
> armazenagem). Tudo foi gerado a partir de um "mundo" controlado (`data/world.json`), o que
> permite saber exatamente qual é a resposta certa de cada pergunta.

## Exemplo

A API respondendo pela interface do Swagger (`/docs`): a pergunta exige juntar dois documentos,
e cada afirmação da resposta cita o documento de onde veio.

![Pergunta ao /ask pelo Swagger: a resposta cita comunicado-m09 e comunicado-contrato-c04](docs/media/ask-swagger.gif)

<details>
<summary>Resposta completa (print)</summary>

![Resposta JSON do /ask com answer, citations e confidence 0,957](docs/media/ask-response.png)

</details>

Ou pelo terminal:

```bash
curl -s -X POST localhost:8001/ask -H 'Content-Type: application/json' \
  -d '{"question": "Qual é o fornecedor do contrato C07?"}'
```

```json
{
  "answer": "O fornecedor do contrato C07 é a **SaúdeVida Planos de Saúde S.A.** [contrato-c07][comunicado-m10]",
  "citations": [
    {"doc_id": "contrato-c07", "snippet": "Contrato C07 - SaúdeVida Planos de Saúde S.A. ..."},
    {"doc_id": "comunicado-m10", "snippet": "| Código | Objeto | Fornecedor | Valor | ..."}
  ],
  "confidence": 0.892
}
```

## Como funciona

```mermaid
flowchart LR
    subgraph Ingestão
        D[Markdown e PDF] --> C[Chunks por seção / cláusula]
        C --> E[Embeddings Voyage AI]
        C --> B[Vetores BM25]
        E --> Q[(Qdrant)]
        B --> Q
    end
    subgraph Pergunta
        P[Pergunta] --> DS[Busca densa]
        P --> SP[Busca BM25]
        DS --> F[Fusão RRF<br/>top-20]
        SP --> F
        F --> R[Reranker<br/>cross-encoder local]
        R --> G[Claude Haiku 5.5<br/>resposta com citações<br/>top-5]
        G --> V[Valida citações]
    end
    Q --> DS
    Q --> SP
```

- **Ingestão:** lê markdown (com metadados no front matter) e PDF. Divide os textos por seção ou
  cláusula e indexa cada trecho no Qdrant com dois vetores: um denso (semântico) e um esparso
  (BM25, por palavra-chave). A ingestão é incremental: só gera embeddings de trechos novos ou
  alterados.
- **Busca híbrida:** a busca densa entende sinônimos e paráfrases; o BM25 acerta identificadores
  como "C04" e "POL-TI-01". As duas listas são combinadas por *Reciprocal Rank Fusion*.
- **Reranking:** um cross-encoder (`BAAI/bge-reranker-base`, rodando localmente em ONNX) lê
  a pergunta junto com cada um dos 20 melhores candidatos e reordena. É mais lento que a busca,
  porém mais preciso: coloca a fonte oficial no topo. O score dele também vira o `confidence`
  da resposta.
- **Geração:** o Claude responde só com base nos trechos recuperados e cita cada afirmação no
  formato `[doc_id]`. Citações de documentos que não foram recuperados são removidas; uma
  resposta sem nenhuma citação válida não é devolvida.
- **Controle de custo:** toda chamada paga (LLM e embeddings) passa por um controle de orçamento,
  com teto por execução e teto total, e fica registrada em `data/cost_ledger.jsonl`.

## Resultados

Avaliação sobre 30 perguntas (`evals/golden.jsonl`) de cinco tipos: simples, siglas, versões
de políticas, multi-hop (exigem juntar documentos) e sem resposta. As métricas de busca são por
documento; as de geração usam o Claude Haiku 5.5 como juiz (*LLM-as-judge*).

| Métrica | Densa | Híbrida | **Híbrida + rerank (atual)** |
|---|---|---|---|
| recall@5 | 0,609 | 0,647 | 0,641 |
| recall@10 | 0,801 | 0,821 | **0,878** |
| MRR | 0,462 | 0,448 | **0,555** |
| citation recall | 0,590 | 0,551 | **0,641** |
| faithfulness | 0,988 | 0,977 | 0,980 |
| answer relevancy | 0,975 | 0,983 | 0,967 |
| correctness | 0,933 | 0,950 | 0,933 |
| recusou perguntas sem resposta | 4/4 | 4/4 | 4/4 |
| busca por pergunta (2 cores) | < 1 s | < 1 s | ~10 s |

O reranking pôs o documento certo mais vezes no topo (MRR +24%) e fez as respostas citarem mais
as fontes oficiais (citation recall). O ganho maior foi nas perguntas sobre versões de
políticas. As métricas de geração variam dentro do ruído do juiz: com 30 perguntas, cada uma
vale ~0,03. O custo é latência, porque o cross-encoder roda em CPU.

### GraphRAG (fase 5): variante opcional

O Claude Haiku 5.5 extraiu de cada documento, com *structured output*, as entidades (contratos,
fornecedores, pessoas, áreas, políticas, reuniões) e as relações entre elas (aprovado por,
fornecido por, participou de, discutiu, substitui...), guardando de quais documentos cada relação
veio. O grafo fica no Neo4j. Na busca, as entidades citadas na pergunta são reconhecidas pelo
nome, sem LLM, e os documentos ligados a elas por até dois saltos entram como uma terceira lista
na fusão RRF, antes do reranker.

**Qualidade da extração** contra o gabarito (`data/world.json`, `evals/graph_quality.py`):
100% das entidades e 99% das relações encontradas, com precisão de 96% e 90%. Os erros estão em
hierarquia e responsáveis por políticas, relações que as perguntas não usam.

| Métrica | Híbrida + rerank (padrão) | Híbrida + grafo + rerank |
|---|---|---|
| recall@5 | 0,641 | 0,660 |
| recall@10 | 0,878 | 0,891 |
| MRR | 0,555 | 0,561 |
| citation recall | 0,641 | 0,660 |
| correctness | 0,933 | 0,933 |
| multi-hop: recall@5 / recall@10 | 0,38 / 0,69 | 0,45 / 0,74 |

O grafo melhora a busca nas perguntas multi-hop ("contratos aprovados por Carlos", "operadora
do plano de saúde"), mas as respostas não mudaram: a correctness ficou igual pergunta a
pergunta. Como o ganho é pequeno e o grafo exige o Neo4j, a extração e uma máquina maior, ele
ficou como **variante opcional** (`RETRIEVER=hybrid_graph_rerank`), e o padrão continua sem
grafo. A primeira versão do grafo não ajudava; o ganho veio de normalizar a ativação pelo grau
dos nós (hubs como uma área inteira não inundam a lista) e de priorizar as relações citadas na
pergunta. Com só 7 perguntas multi-hop, o resultado é indicativo, não definitivo.

O grafo no Neo4j Browser: contratos aprovados por Carlos Eduardo Lima e seus fornecedores, o
caminho que responde a uma das perguntas multi-hop.

![Grafo no Neo4j: Carlos Eduardo Lima ligado a 7 contratos por APPROVED_BY e cada contrato ao fornecedor por SUPPLIED_BY](docs/media/graph-neo4j.png)

Os resultados completos de cada execução, pergunta a pergunta, estão em `evals/results/`.

## Roadmap

| Fase | O que entra | Status |
|---|---|---|
| 0 | Dados fictícios: mundo, documentos e golden dataset | ✅ |
| 1 | Ingestão, busca densa e `POST /ask` | ✅ |
| 2 | Evals e baseline | ✅ |
| 3 | BM25 e fusão RRF (busca híbrida) | ✅ |
| 4 | Reranking com cross-encoder (`BAAI/bge-reranker-base`, top-20 → top-5) | ✅ |
| 5 | GraphRAG: entidades e relações em Neo4j (variante opcional) | ✅ |
| 6 | CI no GitHub Actions com limiar mínimo nas evals | ✅ |
| 7 | Integração com outros serviços: imagem Docker, `GET /health`, propagação de trace | ✅ |

## Stack

Python 3.12 · [uv](https://docs.astral.sh/uv/) · FastAPI + Pydantic v2 · Qdrant · Voyage AI
(`voyage-4-lite`) · Claude (Anthropic API) · fastembed/ONNX (reranker local) · OpenTelemetry · pytest · ruff · mypy · Docker Compose

## Como testar

### 1. Pré-requisitos

- **GitHub Codespaces** (recomendado) ou uma máquina com Docker, Python 3.12 e
  [uv](https://docs.astral.sh/uv/getting-started/installation/). O repositório traz um
  devcontainer (`.devcontainer/devcontainer.json`): o codespace já sobe com Python 3.12, Docker,
  uv 0.13.14 (a mesma versão do Dockerfile) e as dependências instaladas (`uv sync`). Uma
  máquina de **2 cores** basta para o fluxo padrão; escolha **4 cores** se for usar o GraphRAG.
- Duas chaves de API, cadastradas como variáveis de ambiente (no Codespaces: *Settings →
  Codespaces → Secrets*; o devcontainer declara as duas, então o GitHub as pede ao criar o
  codespace):

| Variável | Para quê | Onde obter |
|---|---|---|
| `RAG_ANTHROPIC_API_KEY` | Gerar as respostas (Claude) | [Claude Console](https://platform.claude.com/) |
| `EMBEDDINGS_API_KEY` | Embeddings (Voyage AI) | [dashboard.voyageai.com](https://dashboard.voyageai.com/) |

> ⚠️ Use o nome `RAG_ANTHROPIC_API_KEY`, **não** `ANTHROPIC_API_KEY`. O Claude Code lê
> `ANTHROPIC_API_KEY` automaticamente e passaria a cobrar o uso dele nessa chave.

**Sem nenhuma chave, dá para rodar** os testes, a ingestão e as evals de busca: os embeddings
dos documentos e das perguntas de avaliação estão em cache no repositório
(`data/embeddings/cache.npz`). As chaves só são necessárias para perguntar à API (a pergunta
nova precisa de embedding e de resposta) e para as evals de geração.

| Comando | Chaves necessárias |
|---|---|
| testes, ingestão, `evals.run --no-generation`, `evals.gate` | nenhuma |
| `evals.run` completo (geração + juiz) | `RAG_ANTHROPIC_API_KEY` |
| API `/ask` | as duas |

### 2. Instalar e rodar os testes

```bash
uv sync          # instala as dependências
uv run pytest    # 188 testes, sem chamadas pagas
```

### 3. Subir o Qdrant e ingerir os documentos

```bash
docker compose up -d
uv run python -m src.ingest data/raw
```

Os 150 documentos (já incluídos em `data/raw/`) viram cerca de 1.200 trechos. Com o cache de
embeddings, a ingestão leva **segundos e não chama a API**. A Voyage só é chamada para trechos
novos ou alterados, e o vetor novo entra no cache.

> **Sem cache e sem cartão cadastrado na Voyage**, a conta fica limitada a 3 requisições e 10 mil
> tokens por minuto, e embeddar o corpus inteiro leva cerca de 20 minutos (menos de US$ 0,01).
> O código respeita esse ritmo sozinho e, se for interrompido, continua de onde parou. Com cartão
> cadastrado, aumente os limites com `EMBEDDINGS_REQUESTS_PER_MINUTE` e
> `EMBEDDINGS_TOKENS_PER_MINUTE`.

**Opcional, GraphRAG** (pede um codespace de 4 cores; o Neo4j usa ~1 GB de RAM):

```bash
uv run python -m src.ingest.build_graph data/raw   # monta o grafo no Neo4j
uv run python -m evals.graph_quality               # confere o grafo contra o gabarito
RETRIEVER=hybrid_graph_rerank uv run uvicorn src.api.main:app --port 8001
```

A extração já está em cache (`data/graph/extractions.jsonl`), então montar o grafo não chama a
API. Só documentos novos ou alterados são extraídos, a ~US$ 0,0006 cada. O Neo4j roda sem
senha e só aceita conexões da própria máquina. Se ele estiver fora do ar, a busca segue só com
densa e BM25.

### 4. Subir a API e perguntar

```bash
uv run uvicorn src.api.main:app --port 8001
```

Na primeira execução, o modelo do reranker (~1 GB) é baixado para `.cache/models/`, o que leva
cerca de 1 minuto. Cada pergunta leva ~10 s de busca num codespace de 2 cores, mais a geração.

- Documentação interativa (Swagger): <http://localhost:8001/docs>, para testar pelo navegador.
- Ou via terminal, como no [exemplo](#exemplo) acima.

Algumas perguntas para experimentar:

- "Até que valor um gerente de área pode aprovar um contrato?" (política com duas versões)
- "Qual contrato substituiu o C04 de vigilância, com qual fornecedor e por qual valor?"
- "Qual é o teto anual de reembolso médico?"
- "Quem é o CEO da Nexora?" (não está nos documentos: deve recusar)

Contrato do endpoint `POST /ask`:

| Entrada | Saída |
|---|---|
| `question: str`<br>`k: int = 5` (trechos usados na resposta, de 1 a 20) | `answer: str` (com citações `[doc_id]`)<br>`citations: [{doc_id, snippet}]`<br>`confidence: float` (0 a 1, relevância média dos trechos citados segundo o reranker) |

Erros: `422` para entrada inválida, `429` quando o orçamento estoura, `503` quando o limite de
requisições da Voyage se esgota (tente de novo em um minuto).

`GET /health` devolve `{"status": "ok"}` assim que a API está no ar (não consulta Qdrant nem
Neo4j).

#### Ou tudo em containers

```bash
docker compose --profile app up -d --build
```

Sobe o Qdrant e o Neo4j, roda a ingestão uma vez (serviço `rag-ingest`, vetores do cache, sem
custo) e então a API (serviço `rag-api`) na porta `PORT` (padrão 8001). A imagem já traz o
modelo do reranker. Ela tem cerca de 3 GB, e o primeiro build leva alguns minutos. As chaves vêm das variáveis de ambiente
do host. O `data/cost_ledger.jsonl` é montado no container, então o teto de orçamento conta o
que os scripts locais já gastaram e continua valendo depois de reiniciar.

O disco de um codespace (32 GB) enche depois de alguns builds da imagem. Para liberar espaço,
apague o cache de build: `docker builder prune -f` (o próximo build só demora mais).

#### Tracing (OpenTelemetry)

A API continua o trace de quem a chama: se a requisição traz o header W3C `traceparent`, os
spans deste serviço entram no mesmo trace. Sem o header, a API começa um trace novo. Cada
`/ask` gera esta árvore:

```
POST /ask
└─ rag.ask                      retriever, k, citações, confiança, custo total
   ├─ rag.retrieve              doc_ids recuperados
   │  └─ embeddings voyage-4-lite   (só se a pergunta não está no cache)
   └─ rag.generate
      └─ budgeted chat claude-haiku-5-5   tokens e custo
         └─ anthropic.messages.create     span do próprio SDK (gen_ai.*)
```

Os spans só saem do processo se houver um endpoint OTLP/HTTP configurado, por exemplo o do
Langfuse:

```bash
export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=https://<host>/api/public/otel/v1/traces
export OTEL_EXPORTER_OTLP_TRACES_HEADERS="Authorization=Basic $(echo -n 'pk-...:sk-...' | base64 -w0)"
```

O `/health` não é rastreado, para o healthcheck não encher o backend de traces.

### 5. Rodar as evals (opcional)

```bash
uv run python -m evals.run                      # busca + geração + juiz: ~US$ 0,02, ~7 min
uv run python -m evals.run --no-generation      # só métricas de busca: sem custo, sem chave
uv run python -m evals.gate                     # o gate da CI: busca vs. limiares mínimos
uv run python -m evals.run --retriever hybrid   # compara variantes: dense | sparse | hybrid |
                                                #   dense_rerank | hybrid_rerank | graph |
                                                #   hybrid_graph | hybrid_graph_rerank
```

Cada execução grava um JSON em `evals/results/` e imprime o custo da execução e o acumulado.

## Integração contínua

A cada push e pull request, o [GitHub Actions](.github/workflows/ci.yml) roda, **sem chaves de
API e sem nenhuma chamada paga**. Os únicos secrets são `DOCKERHUB_USERNAME` e
`DOCKERHUB_TOKEN` (um access token de leitura do Docker Hub): sem login, os runners compartilham
o limite de downloads anônimos e o pull das imagens do Neo4j e do Qdrant falha com
`429 Too Many Requests`. Num fork, cadastre os dois em *Settings → Secrets and variables →
Actions*.

1. `ruff check`, `ruff format --check`, `mypy` (strict) e `pytest`, com o Neo4j como serviço
   para os testes de integração do grafo;
2. um **gate de qualidade**: sobe o Qdrant, ingere os documentos a partir do cache de
   embeddings, mede a busca do retriever padrão nas 30 perguntas e falha se recall@5, recall@10
   ou MRR ficarem abaixo dos mínimos (`eval_gate_min` em `src/config.py`, cerca de uma pergunta
   abaixo dos valores medidos). O relatório fica como artefato da execução.

As evals de geração (resposta + juiz) custam ~US$ 0,02 por execução e ficam fora da CI: rodam
localmente, e o resultado é commitado em `evals/results/` junto com a mudança que avaliam.

![Execução do GitHub Actions: jobs "ruff, mypy, pytest" e "retrieval quality gate" aprovados](docs/media/ci-run.png)

## Custos e limites

Os limites ficam em `src/config.py` e podem ser trocados por variável de ambiente:

| Limite | Padrão | Variável |
|---|---|---|
| Teto total do projeto | US$ 0,60 | `BUDGET_TOTAL_USD` |
| Teto por execução de script | US$ 0,20 | `BUDGET_PER_RUN_USD` |

O crédito da API (US$ 5,00) é dividido com dois outros projetos que vão consumir este serviço.
A fatia deste é o que já foi gasto mais US$ 0,20 para as chamadas que eles farão ao `/ask`.

Antes de cada chamada, o custo estimado é comparado com os dois tetos. Se algum for ultrapassado,
a execução para com `BudgetExceededError` sem fazer a chamada. Todo o projeto até a fase 5
custou cerca de US$ 0,40 (a extração do grafo, US$ 0,08). O reranker roda localmente e não tem custo de API.

## Estrutura

```
src/
  ingest/       leitura de markdown e PDF, chunking, indexação (densa + BM25),
                extração de entidades/relações (extraction.py) e montagem do grafo
  retrieval/    dense.py, sparse.py, bm25.py, fusion.py (RRF), rerank.py, graph.py, factory.py
  generation/   prompt, chamada ao Claude e validação de citações
  api/          FastAPI: POST /ask
  graph_db.py   consultas Cypher ao Neo4j
  embeddings.py Voyage AI com controle de ritmo
  embedding_cache.py  cache de embeddings versionado (CI e clones sem chave)
  costs.py      orçamento e registro de custos
  config.py     todas as configurações
evals/          golden dataset, métricas, juiz LLM, qualidade do grafo, gate da CI e resultados
data/           mundo fictício (world.json), documentos gerados (raw/), cache da extração
                (graph/) e cache de embeddings (embeddings/)
.github/        workflow da CI
scripts/        geração do mundo, dos documentos e do golden dataset; capturas do README
docs/media/     prints e GIF do README (scripts/capture_media.py)
tests/          testes (espelham src/ e evals/)
```

Os documentos e o golden dataset já estão no repositório. Os scripts em `scripts/` só são
necessários para gerá-los de novo.

As imagens deste README são capturadas do projeto rodando, com a API e o Neo4j no ar:
`uv run --with playwright python -m scripts.capture_media` (o Playwright não é dependência do
projeto; a captura do Swagger faz uma pergunta real, ~US$ 0,001).
