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

## 📈 Resultados do Benchmark (10 Perguntas Ambíguas de Controlling)

| Estratégia de Information Retrieval | Precisão na Recuperação (Recall@2) | Troca de Período Fiscal / Unidade | Respostas Auditáveis com Fonte |
| --- | --- | --- | --- |
| **A. Busca Vetorial Pura (Baseline)** | 90.0% (9/10) | 10.0% (Erro de contexto) | 90.0% |
| **B. Busca Híbrida + Metadados Semânticos** | **100.0% (10/10)** | **0% (Bloqueado por Schema neste conjunto)** | **100.0%** |

> **Limitações Metodológicas:** O benchmark avalia **`n = 10` perguntas curadas** (amostra pequena, sem intervalo de confiança estatístico para produção em escala). A implementação usa exclusivamente **ChromaDB** (não utiliza FAISS) e testa precisão de **recuperação (`Recall@2`)**, não acurácia de geração ponta a ponta sob carga real.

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
