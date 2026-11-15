# Assistente de Consulta

Assistente inteligente de **apoio** a consultas médicas via transcrição de fala
e modelos de linguagem executados localmente. Projeto de pesquisa (PIBITI):
*Desenvolvimento de um Assistente Inteligente para Apoio em Consultas Médicas
via Transcrição e LLMs*.

> **Aviso de responsabilidade clínica.** Este sistema é exclusivamente uma
> ferramenta de apoio à decisão clínica. Ele **não** realiza diagnósticos,
> **não** prescreve medicamentos ou dosagens e **não** determina tratamentos,
> exames ou encaminhamentos. Hipóteses geradas pela IA são sempre identificadas
> como tal e exigem avaliação do profissional de saúde.

## Arquitetura

Pipeline modular, conforme "Materiais e Métodos" do Projeto de Pesquisa:

```
(a) captura de áudio ─► (b) STT local ─► (c) limpeza determinística
   ─► (d) blocos por pausa/tamanho/tempo + palavras-chave
   ─► critérios limitantes (seleção determinística)
   ─► (e) LLM de decisão de relevância ─► [RAG contextual] ─► (f) LLM de insights
   ─► salvaguardas clínicas ─► apresentação
```

| Módulo | Responsabilidade | Situação |
|---|---|---|
| `transcription/` | Contrato `TranscriptSource`; fonte simulada (JSON) | Contrato pronto; motor STT **pendente de seleção** |
| `processing/cleaning.py` | Remoção de hesitações, repetições e fragmentação | Implementado |
| `processing/segmentation.py` | Blocos por pausa, tamanho e tempo (incremental) | Implementado |
| `processing/keywords.py` | Detecção de palavras-chave por léxico JSON | Implementado (léxico **preliminar**) |
| `processing/selection.py` | Critérios limitantes de envio ao LLM + contexto | Implementado |
| `llm/` | Interface `LLMClient`; cliente Ollama local | Implementado |
| `analysis/relevance.py` | Decisão de relevância clínica via LLM | Implementado (llama3) |
| `retrieval/` | Contrato `Retriever` com fontes rastreáveis | Contrato pronto; base de conhecimento **pendente** |
| `analysis/insights.py` | Insights separando relato / evidência / inferência | Implementado (modelo médico **pendente**) |
| `analysis/safety.py` | Bloqueio de prescrição, dosagem, conduta, diagnóstico | Implementado (salvaguarda mínima) |
| `pipeline.py` | Orquestração em lote e contínua, com registro | Implementado |
| `cli.py` | Execução de consultas simuladas | Implementado (ferramenta de desenvolvimento) |

Detalhes e decisões técnicas: [docs/ARQUITETURA.md](docs/ARQUITETURA.md).

## Requisitos

- Python 3.10+ (apenas biblioteca padrão nesta etapa)
- [Ollama](https://ollama.com) local com o modelo `llama3` (`ollama pull llama3`) — necessário
  apenas para as etapas com LLM

## Uso

Somente etapas determinísticas (não requer Ollama):

```bash
python -m assistente_consulta exemplos/consulta_simulada.json --sem-llm
```

Pipeline completo com LLM local, gravando o registro de rastreabilidade:

```bash
python -m assistente_consulta exemplos/consulta_simulada.json --json saidas/registro.json
```

Configuração por variáveis de ambiente: `ASSISTENTE_OLLAMA_URL`,
`ASSISTENTE_MODELO_RELEVANCIA`, `ASSISTENTE_MODELO_INSIGHTS`,
`ASSISTENTE_PALAVRAS_CHAVE` (léxico alternativo).

## Testes

```bash
python -m unittest discover -s tests -t .
```

Os testes não dependem do Ollama (usam LLM simulado e servidor HTTP local).
Todos os dados de teste e exemplos são **fictícios**.

## Estrutura

```
assistente_consulta/   pacote principal
exemplos/              transcrições simuladas fictícias
tests/                 testes automatizados (unittest)
docs/                  documentação técnica
prototipos/            protótipo inicial (registro histórico)
```
