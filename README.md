# Assistente de Consulta

Assistente inteligente de **apoio** a consultas médicas via transcrição de fala
e modelos de linguagem executados localmente. Projeto de pesquisa (PIBITI):
*Desenvolvimento de um Assistente Inteligente para Apoio em Consultas Médicas
via Transcrição e LLMs*.

**Escopo clínico atual: cardiologia.** A base de conhecimento do RAG usa
diretrizes da Sociedade Brasileira de Cardiologia ([lista de fontes](docs/FONTES_RAG.md)),
e o exemplo principal é uma consulta fictícia de cardiologia
(`exemplos/consulta_cardiologia.json`).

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
| `audio/` | Captura do microfone e leitura de arquivos (PyAV), fragmentação por silêncio | Implementado (11/26) |
| `transcription/stt.py` | STT local com faster-whisper, confiança e trechos incertos | Implementado (11/26) |
| `transcription/speakers.py` | Diarização pyannote.audio + rótulos globais de falantes | Implementado; **requer `HF_TOKEN`** para baixar o modelo |
| `transcription/streaming.py` | Transcrição contínua com registro de lacunas e atrasos | Implementado (11/26) |
| `transcription/simulated.py` | Transcrição simulada (JSON) para testes | Implementado |
| `processing/cleaning.py` | Remoção de hesitações, repetições e fragmentação | Implementado |
| `processing/segmentation.py` | Blocos por pausa, tamanho e tempo (incremental) | Implementado |
| `processing/keywords.py` | Detecção de palavras-chave por léxico JSON | Implementado (léxico **preliminar**) |
| `processing/selection.py` | Critérios limitantes de envio ao LLM + contexto | Implementado |
| `llm/` | Interface `LLMClient`; cliente Ollama local (`ollama-python`) | Implementado |
| `analysis/relevance.py` | Decisão de relevância clínica via LLM | Implementado (`llama3.2:3b`) |
| `retrieval/` | Contrato `Retriever` com fontes rastreáveis; busca BM25 (`LexicalRetriever`) nas diretrizes de cardiologia | Busca lexical implementada (linha de base); busca vetorial (BGE-M3 + Qdrant) **pendente** |
| `analysis/insights.py` | Insights separando relato / evidência / inferência | Implementado (modelo médico **pendente**) |
| `analysis/safety.py` | Bloqueio de prescrição, dosagem, conduta, diagnóstico | Implementado (salvaguarda mínima) |
| `pipeline.py` | Orquestração em lote e contínua, com registro | Implementado |
| `cli.py` | Execução com JSON simulado, arquivo de áudio ou microfone | Implementado (ferramenta de desenvolvimento) |

Detalhes e decisões técnicas: [docs/ARQUITETURA.md](docs/ARQUITETURA.md).

## Requisitos

- Python 3.10+ e o cliente oficial do Ollama: `pip install -e .` (instala `ollama`)
- [Ollama](https://ollama.com) local com o modelo `llama3.2:3b` (`ollama pull llama3.2:3b`) — necessário
  apenas para as etapas com LLM
- Captura de áudio e STT (opcional): `pip install -e .[stt]` (faster-whisper, PyAV, numpy).
  O modelo Whisper é baixado na primeira execução (`small` ≈ 480 MB) e roda localmente.
- Diarização (opcional): `pip install -e .[diarizacao]` (pyannote.audio + torch CPU). O modelo
  `pyannote/speaker-diarization-community-1` é de acesso restrito: aceite os termos em
  <https://hf.co/pyannote/speaker-diarization-community-1>, crie um token de leitura em
  <https://hf.co/settings/tokens> e defina a variável de ambiente `HF_TOKEN`. O token só é
  usado para o download; a inferência é local. Sem ele, os falantes ficam como `DESCONHECIDO`.

Ambiente recomendado:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e .[stt,diarizacao]
```

## Uso

Somente etapas determinísticas (não requer Ollama):

```bash
python -m assistente_consulta exemplos/consulta_cardiologia.json --sem-llm
```

Pipeline completo com LLM local, gravando o registro de rastreabilidade:

```bash
python -m assistente_consulta exemplos/consulta_cardiologia.json --json saidas/registro.json
```

Com recuperação de evidências nas diretrizes (pasta gerada por
`scripts/preparar_fontes_rag.py`, ver [docs/FONTES_RAG.md](docs/FONTES_RAG.md)).
Trechos com posologia ficam de fora (`--incluir-posologia` os inclui);
`--sempre-recuperar` busca evidências em todo bloco relevante, mesmo quando o
modelo de relevância não pede (o `llama3.2:3b` não pediu nos testes):

```bash
python -m assistente_consulta exemplos/consulta_cardiologia.json --base-conhecimento saidas/fontes_rag/limpo --sempre-recuperar
```

Transcrição de um arquivo de áudio (somente STT, gravando a transcrição):

```bash
python -m assistente_consulta --audio consulta.wav --somente-transcricao --salvar-transcricao saidas/transcricao.json
```

Captura contínua do microfone com o pipeline completo (Ctrl+C encerra):

```bash
python -m assistente_consulta --listar-dispositivos
python -m assistente_consulta --microfone --sem-llm
```

Áudio de consulta FICTÍCIA para testes (vozes pt-BR do Windows, uma por
interlocutor), com transcrição de referência para avaliação do STT:

```bash
python scripts/gerar_audio_simulado.py exemplos/consulta_cardiologia.json saidas/consulta_cardiologia
```

Configuração por variáveis de ambiente: `ASSISTENTE_OLLAMA_URL`,
`ASSISTENTE_MODELO_RELEVANCIA`, `ASSISTENTE_MODELO_INSIGHTS`,
`ASSISTENTE_PALAVRAS_CHAVE` (léxico alternativo), `ASSISTENTE_BASE_CONHECIMENTO`, `ASSISTENTE_MODELO_STT`,
`ASSISTENTE_STT_DISPOSITIVO`, `ASSISTENTE_STT_PRECISAO`,
`ASSISTENTE_MODELO_DIARIZACAO`, `HF_TOKEN`.

### Demonstração no navegador (local)

```bash
.venv/Scripts/python -m assistente_consulta.web
```

Abre em http://127.0.0.1:8765. Na mesma aba, **Gravar pelo microfone** usa o
módulo de captura do projeto e mostra o nível do som e a transcrição ao vivo
(sem LLM; o áudio não é salvo). A aba "Executar áudio" envia um arquivo ao
servidor local, que roda faster-whisper e Ollama na própria máquina e devolve
as etapas em tempo real. Sem o servidor local (por exemplo, na página publicada), a página
apenas orienta como iniciá-lo. Use apenas dados fictícios.

## Testes

```bash
python -m unittest discover -s tests -t .
```

Os testes não dependem do Ollama nem dos modelos de STT/diarização (usam
componentes simulados). Testes de áudio são pulados se numpy/PyAV não estiverem
instalados.
Todos os dados de teste e exemplos são **fictícios**.

## Estrutura

```
assistente_consulta/   pacote principal
exemplos/              transcrições simuladas fictícias
scripts/               utilitários (geração de áudio fictício)
tests/                 testes automatizados (unittest)
docs/                  documentação técnica
prototipos/            protótipo inicial (registro histórico)
```
