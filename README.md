# RAG corporativo com busca híbrida, reranking e GraphRAG

Assistente que responde perguntas sobre documentos internos de uma empresa, **sempre citando as
fontes**. Se não encontra a resposta nos documentos, ele diz que não encontrou em vez de inventar.

Projeto de portfólio para AI Engineering, construído em fases. **Cada técnica nova só entra com
ganho medido** por um conjunto de avaliações (evals) sobre perguntas com resposta conhecida.

> Os documentos são de uma empresa **fictícia**, a Nexora Logística S.A. (transporte e
> armazenagem). Tudo foi gerado a partir de um "mundo" controlado (`data/world.json`), o que
> permite saber exatamente qual é a resposta certa de cada pergunta.

## Exemplo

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

Os resultados completos de cada execução, pergunta a pergunta, estão em `evals/results/`.

## Roadmap

| Fase | O que entra | Status |
|---|---|---|
| 0 | Dados fictícios: mundo, documentos e golden dataset | ✅ |
| 1 | Ingestão, busca densa e `POST /ask` | ✅ |
| 2 | Evals e baseline | ✅ |
| 3 | BM25 e fusão RRF (busca híbrida) | ✅ |
| 4 | Reranking com cross-encoder (`BAAI/bge-reranker-base`, top-20 → top-5) | ✅ |
| 5 | GraphRAG: entidades e relações em Neo4j | ⏳ próxima |
| 6 | CI no GitHub Actions com limiar mínimo nas evals | — |

## Stack

Python 3.12 · [uv](https://docs.astral.sh/uv/) · FastAPI + Pydantic v2 · Qdrant · Voyage AI
(`voyage-4-lite`) · Claude (Anthropic API) · fastembed/ONNX (reranker local) · pytest · ruff · mypy · Docker Compose

## Como testar

### 1. Pré-requisitos

- **GitHub Codespaces** (recomendado: já vem com Docker e Python) ou uma máquina com Docker,
  Python 3.12 e [uv](https://docs.astral.sh/uv/getting-started/installation/).
- Duas chaves de API, cadastradas como variáveis de ambiente (no Codespaces: *Settings →
  Codespaces → Secrets*, depois reinicie o codespace):

| Variável | Para quê | Onde obter |
|---|---|---|
| `RAG_ANTHROPIC_API_KEY` | Gerar as respostas (Claude) | [Claude Console](https://platform.claude.com/) |
| `EMBEDDINGS_API_KEY` | Embeddings (Voyage AI) | [dashboard.voyageai.com](https://dashboard.voyageai.com/) |

> ⚠️ Use o nome `RAG_ANTHROPIC_API_KEY`, **não** `ANTHROPIC_API_KEY`. O Claude Code lê
> `ANTHROPIC_API_KEY` automaticamente e passaria a cobrar o uso dele nessa chave.

**Os testes automatizados não precisam de nenhuma chave** (passo 2). As chaves só são usadas na
ingestão, na API e nas evals.

### 2. Instalar e rodar os testes

```bash
uv sync          # instala as dependências
uv run pytest    # 131 testes, sem chamadas pagas
```

### 3. Subir o Qdrant e ingerir os documentos

```bash
docker compose up -d
uv run python -m src.ingest data/raw
```

Os 150 documentos (já incluídos em `data/raw/`) viram cerca de 1.200 trechos. Custa menos de
US$ 0,01 e fica dentro da cota gratuita da Voyage.

> **Sem cartão cadastrado na Voyage**, a conta fica limitada a 3 requisições e 10 mil tokens por
> minuto e a ingestão leva **cerca de 20 minutos**. O código respeita esse ritmo sozinho. Se ela
> for interrompida, basta rodar o mesmo comando de novo: ela continua de onde parou. Com cartão
> cadastrado, aumente os limites com `EMBEDDINGS_REQUESTS_PER_MINUTE` e
> `EMBEDDINGS_TOKENS_PER_MINUTE`.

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

### 5. Rodar as evals (opcional)

```bash
uv run python -m evals.run                      # busca + geração + juiz: ~US$ 0,02, ~7 min
uv run python -m evals.run --no-generation      # só métricas de busca: custo quase zero
uv run python -m evals.run --retriever hybrid   # compara variantes: dense | sparse | hybrid |
                                                #   dense_rerank | hybrid_rerank
```

Cada execução grava um JSON em `evals/results/` e imprime o custo da execução e o acumulado.

## Custos e limites

Os limites ficam em `src/config.py` e podem ser trocados por variável de ambiente:

| Limite | Padrão | Variável |
|---|---|---|
| Teto total do projeto | US$ 5,00 | `BUDGET_TOTAL_USD` |
| Teto por execução de script | US$ 0,50 | `BUDGET_PER_RUN_USD` |

Antes de cada chamada, o custo estimado é comparado com os dois tetos. Se algum for ultrapassado,
a execução para com `BudgetExceededError` sem fazer a chamada. Todo o projeto até a fase 4
custou cerca de US$ 0,30. O reranker roda localmente e não tem custo de API.

## Estrutura

```
src/
  ingest/       leitura de markdown e PDF, chunking e indexação (densa + BM25)
  retrieval/    dense.py, sparse.py, bm25.py, fusion.py (RRF), rerank.py, factory.py
  generation/   prompt, chamada ao Claude e validação de citações
  api/          FastAPI: POST /ask
  embeddings.py Voyage AI com controle de ritmo
  costs.py      orçamento e registro de custos
  config.py     todas as configurações
evals/          golden dataset, métricas, juiz LLM e resultados
data/           mundo fictício (world.json) e documentos gerados (raw/)
scripts/        geração do mundo, dos documentos e do golden dataset
tests/          testes (espelham src/ e evals/)
```

Os documentos e o golden dataset já estão no repositório. Os scripts em `scripts/` só são
necessários para gerá-los de novo.
