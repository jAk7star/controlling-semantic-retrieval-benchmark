# 📊 Controlling Semantic Retrieval Benchmark (`Information Retrieval` + `Semantic Modeling`)

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![Vector DB](https://img.shields.io/badge/Vector%20DB-ChromaDB-orange.svg)
![Semantic Modeling](https://img.shields.io/badge/Schema-Pydantic%20v2-green.svg)
![Domain](https://img.shields.io/badge/Domain-Financial%20Controlling-purple.svg)

## 🎯 O Problema de Negócio (Finance AI Assistant)
Assistentes de IA aplicados à **Controladoria (Controlling)** falham criticamente quando consultam relatórios financeiros não estruturados (notas explicativas, fechamentos trimestrais e análises de variação) usando apenas busca vetorial tradicional. Perguntas como *"Qual foi a margem operacional realizada no Q3?"* frequentemente misturam documentos de **2025 vs. 2026**, números **Orçados (Budget) vs. Realizados (Actual)** ou unidades de negócio distintas.

## 🏗️ Arquitetura Comparativa (A/B Retrieval Benchmark)

```text
[Pergunta Ambígua de Controlling]
               │
       ┌───────┴───────┐
       ▼               ▼
[ABORDAGEM A]    [ABORDAGEM B]
Vector Search    Semantic Query Parser (Pydantic v2)
(Cosseno Puro)         │
       │               ▼
       │         Hybrid Search (ChromaDB + Metadata Filter)
       └───────┬───────┘
               ▼
[Avaliação de Precisão & Taxa de Alucinação]
```

## 📈 Resultados do Benchmark (`n = 30`: `25` in-scope + `5` out-of-scope)

Executado com `chromadb==1.5.9` + `tokenizers==0.20.3` (`python -m src.benchmark`, `pytest -v` → `3 passed`):

| Estratégia de Information Retrieval | Recall@2 In-Scope (`n = 25`) | Refusal Rate Out-of-Scope (`n = 5`) |
| --- | :---: | :---: |
| **A. Busca Vetorial Pura (Baseline)** | `96.0%` (`24/25`) | `0.0%` (`0/5`) |
| **B. Busca Híbrida + Metadados Semânticos** | **`100.0%` (`25/25`)** | **`100.0%` (`5/5`)** |

> **Nota Metodológica:** A busca vetorial pura acerta `96,0%` no corpus pequeno de 15 documentos, mas **nunca recusa** perguntas sobre períodos fiscais ou cenários inexistentes (`0,0%` refusal rate), retornando sempre os vizinhos mais próximos. O filtro `where` em ChromaDB (validado por Pydantic v2) bloqueia `5/5` consultas fora de escopo (`100,0%` refusal rate neste conjunto). A implementação usa exclusivamente **ChromaDB** (não utiliza FAISS), e o corpus ainda é sintético/curado (não representa carga real de produção).
>
> *(Execução histórica anterior em `n = 10` in-scope: `90.0%` vetorial vs. `100.0%` híbrida.)*

## 🧠 Trajetória de Aprendizado (Learning Agility)

* **O Gap Inicial:** Já estruturava contextos determinísticos em JSON (`career-rag-ats-engine`) e dominava fundamentos de busca vetorial (Microsoft AI-103), mas precisava provar quantitativamente por que metadados semânticos superam embeddings puros em domínios financeiros ambíguos.
* **A 1ª Abordagem e Falha:** Na baseline vetorial pura, perguntas sobre *EBITDA* e *OPEX* retornavam trechos semanticamente parecidos, porém de exercícios fiscais errados ou de cenários *Budget* em vez de *Actual*.
* **A Solução de Engenharia:** Modelei um contrato semântico estrito em **Pydantic v2** (`ControllingMetadata` e `QuerySemanticFilter`) acoplado ao filtro `where` do **ChromaDB**, garantindo recuperação determinística antes da geração de resposta pelo LLM.

## 🚀 Como Executar

```bash
pip install -r requirements.txt
pytest
python -m src.benchmark
```

## 🔌 MCP Integration (Read-Only Adapter)

O repositório expõe um servidor **Model Context Protocol (MCP)** somente leitura em [`src/mcp_server.py`](src/mcp_server.py) via `FastMCP("controlling-semantic-retrieval")` (`stdio`), reutilizando `src/schemas.py`, `src/indexer.py` e `src/retrievers.py` sem modificá-los.

- **Tools:** `search_controlling_notes` (mapeia `scenario` → `report_type` e retorna `status="refused_out_of_scope"` quando filtros não batem ou são inválidos) e `list_supported_metadata_values`.
- **Resources:** `controlling://schema/metadata` e `controlling://benchmark/summary`.

```bash
# Iniciar servidor MCP (stdio)
python -m src.mcp_server
```

Exemplo de configuração para clientes MCP (Claude Desktop / Cursor / Antigravity):

```json
{
  "mcpServers": {
    "controlling-semantic-retrieval": {
      "command": "python",
      "args": ["-m", "src.mcp_server"]
    }
  }
}
```
