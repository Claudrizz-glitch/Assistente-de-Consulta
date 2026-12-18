# Arquitetura e decisões técnicas

Fonte autoritativa de requisitos: **Projeto de Pesquisa** (PIBITI), versão
atualizada com levantamento de requisitos (RF/RNF/RN), casos de uso
(CSU01–CSU12) e definição da stack tecnológica. Este documento registra como
cada requisito foi traduzido em código e o que permanece em aberto.

## Stack tecnológica (definida no Projeto de Pesquisa)

| Camada | Tecnologia | Situação no código |
|---|---|---|
| Linguagem | Python | Em uso |
| Áudio | PyAV | Em uso (`audio/pyav_source.py`) — 11/26 |
| STT | faster-whisper | Em uso (`transcription/stt.py`) — 11/26 |
| Diarização | pyannote.audio | Em uso (`transcription/speakers.py`) — requer `HF_TOKEN` |
| NLP básico | Python + regex | Em uso (`processing/`) |
| LLM runtime / modelo | Ollama / Llama | Em uso (`llm/`) |
| Cliente LLM | ollama-python | Em uso (`llm/ollama.py`) |
| Modelo Llama inicial | Llama 3.2 3B | Em uso como padrão (`llama3.2:3b`) |
| Embeddings, banco vetorial, RAG | BGE-M3, Sentence Transformers, Qdrant, RAG próprio | Etapa futura (contrato `retrieval.Retriever` pronto; busca lexical BM25 como linha de base) |
| Interface | Streamlit | Etapa futura |
| Avaliação | jiwer, pyannote.metrics, Ragas, Pandas, Jupyter, scikit-learn | Etapa futura (12/26 em diante) |

## Rastreabilidade requisito → implementação

| Projeto de Pesquisa | Implementação |
|---|---|
| (a) Captura de áudio — RF01, RF02, CSU02 | `audio.pyav_source.MicrophoneSource` / `FileAudioSource` + `audio.chunking.SilenceChunker` |
| (b) STT local contínuo, múltiplos interlocutores — RF03, CSU03 | `transcription.stt.FasterWhisperTranscriber`, `transcription.speakers.PyannoteDiarizer`, `transcription.streaming.StreamingTranscriptSource` |
| (c) Limpeza: ruídos, repetição, fragmentação | `processing.cleaning.TextCleaner` |
| (d) Blocos por pausa, tamanho, tempo e palavras-chave | `processing.segmentation.BlockBuilder` + `processing.keywords.KeywordDetector` |
| Critérios limitantes de envio ao LLM (custo e contexto) | `processing.selection.SelectionPolicy` |
| (e) Bloco com palavra-chave → LLM de decisão | `analysis.relevance.RelevanceClassifier` |
| 04/27 Base de conhecimento e RAG local | `retrieval.Retriever` (contrato), `NullRetriever`, `LexicalRetriever` (BM25 sobre as diretrizes limpas) |
| (f) Insights com LLM de domínio médico | `analysis.insights.InsightGenerator` |
| 06/27 Interface de usuário | Não implementado (etapa futura); CLI apenas para desenvolvimento |
| Avaliação em cenários simulados | `transcription.SimulatedTranscriptSource`, `exemplos/` e registro JSON do pipeline |

## Decisões técnicas tomadas

1. **Dependências mínimas.** O núcleo depende só do `ollama` (cliente
   oficial). Texto, blocos e análise usam apenas a biblioteca padrão.
   Áudio/STT (`.[stt]`) e diarização (`.[diarizacao]`) são extras opcionais com
   importação tardia. Os testes usam `unittest`.
2. **Ollama via `ollama-python`** (cliente oficial, conforme a stack), em vez
   de `ollama run` por subprocesso (protótipo). Usa saída JSON estruturada
   (`format="json"`) e temperatura 0 para reprodutibilidade. Erros do cliente
   (servidor inacessível, modelo inexistente, timeout) viram `LLMError`, sem
   alterar o contrato `LLMClient`. Continua 100% local.
3. **Modelo padrão `llama3.2:3b`** para relevância e insights: é o "modelo
   Llama inicial" da stack (português oficialmente suportado, menor custo).
   Configurável por `ASSISTENTE_MODELO_RELEVANCIA` / `ASSISTENTE_MODELO_INSIGHTS`.
   O modelo médico especializado não é obrigatório na V1.
4. **Política de seleção determinística antes do LLM**: palavra-chave
   obrigatória, tamanho mínimo e não reenvio de blocos idênticos. Blocos
   anteriores (janela configurável, padrão 1) acompanham o bloco como
   contexto. Os limiares padrão (pausa 2,5 s; 600 caracteres; 60 s; mínimo
   20 caracteres) são valores iniciais a calibrar nos testes do cronograma.
5. **RAG contextual**: o modelo de relevância indica `necessita_evidencias`;
   a recuperação só é acionada nesse caso.
6. **Separação de origem da informação** (`InsightKind`):
   - *relato* — só é aceito com citação literal localizada no bloco
     analisado (caso contrário é descartado e registrado como aviso);
   - *evidência* — produzida exclusivamente pelo recuperador, sempre com fonte;
     o LLM não pode criar evidências, apenas referenciá-las por id (ids
     inexistentes são descartados);
   - *inferência* — hipótese da IA, sempre exibida como não confirmada.
7. **Salvaguardas clínicas determinísticas** (`analysis/safety.py`): itens com
   dosagem, posologia, prescrição, conduta determinada ou diagnóstico
   apresentado como certo são bloqueados e registrados. É uma salvaguarda
   mínima baseada em padrões, complementar às instruções do prompt.
8. **Falhas conservadoras**: erro do LLM ou resposta inválida ⇒ bloco não
   relevante / insight não gerado, com o erro registrado. Falha do
   recuperador não interrompe a geração e é registrada.
9. **Rastreabilidade**: cada bloco gera um `BlockResult` serializável com
   segmentos, palavras-chave, motivo de não envio, decisão, evidências,
   itens bloqueados e avisos (`--json`).
10. **Processamento contínuo**: `ConsultationPipeline.stream` e
    `BlockBuilder.add/flush` processam segmentos à medida que chegam,
    preparando a integração com STT em tempo real.

## Captura de áudio e STT (cronograma 11/26)

Fluxo: `AudioSource` (PyAV) → fragmentos → `FasterWhisperTranscriber` →
`PyannoteDiarizer` → `assign_speakers` → `TranscriptSegment` →
`ConsultationPipeline.stream`.

11. **Formato interno do áudio**: float32 mono 16 kHz, reamostrado pelo PyAV
    na leitura, que é o formato de entrada do faster-whisper e do pyannote.
12. **Fragmentação por silêncio** (`SilenceChunker`): depois de no mínimo 5 s,
    corta no primeiro silêncio de 0,5 s (RMS < 0,01); sem silêncio, corta em
    20 s. Assim evita cortar palavras e mantém a latência limitada. Os valores
    são iniciais e serão calibrados em 12/26.
13. **faster-whisper**: padrão `small`, `int8`, CPU (o hardware de
    desenvolvimento não tem GPU CUDA), idioma `pt`, `vad_filter` ligado
    (fragmentos sem fala não geram texto, CSU03 A1) e marcação temporal por
    palavra. O tamanho do modelo não é fixado pela stack e é configurável.
14. **Confiança e incerteza** (CSU03 A2, RN18): `confidence = exp(avg_logprob)`.
    Um trecho é marcado como incerto se `avg_logprob < -1,0` ou
    `no_speech_prob > 0,6`. Trechos incertos são mantidos e chegam ao LLM com
    a marca `[transcrição incerta]`.
15. **Diarização por palavra**: os turnos do pyannote (versão
    "exclusive", sem sobreposição) são cruzados com os tempos de cada
    palavra. Um segmento do Whisper que contenha falas de duas pessoas é
    dividido na troca de falante.
16. **Rótulos globais de falantes** (`SpeakerRegistry`): como cada fragmento é
    diarizado isoladamente, os rótulos locais do pyannote são associados aos
    falantes já conhecidos por similaridade de cosseno dos embeddings de voz
    (limiar 0,5), gerando `FALANTE_1`, `FALANTE_2`, ... estáveis durante a
    consulta. A associação de cada falante a um papel (médico/paciente),
    prevista no CSU01, depende da interface (06/27).
17. **Tratamento de falhas** (`StreamingTranscriptSource`): falha do STT gera
    uma lacuna registrada e a captura continua (CSU03 E1). Falha da diarização
    mantém o texto com falante `DESCONHECIDO` (CSU03 A3). Saturação do áudio
    (CSU02 A1) e processamento mais lento que o tempo real (CSU03 E2) também
    são registrados. Tudo vai para `eventos` no JSON da transcrição (RNF21).
18. **Áudio de teste fictício**: `scripts/gerar_audio_simulado.py` sintetiza
    a consulta simulada com duas vozes pt-BR locais do Windows e grava a
    transcrição de referência com os tempos reais, base para medir WER/DER
    com jiwer/pyannote.metrics em 12/26. Arquivos de áudio não são versionados.

### Verificação realizada (11/26)

- Captura real do microfone ("Microfone (Realtek(R) Audio)") via DirectShow:
  fragmentos contínuos com tempos corretos.
- Áudio fictício de 69 s (2 vozes) → faster-whisper `small`/int8/CPU: todas
  as 16 falas transcritas corretamente, com pequenas variações. O pipeline
  completo (áudio → blocos) levou cerca de 34 s, incluindo o carregamento
  do modelo, ou seja, mais rápido que o tempo real nesta CPU (Ryzen 7 7735HS).
  O resultado reproduziu os mesmos 4 blocos e as mesmas decisões de seleção
  da transcrição simulada original.
- Diarização real **não verificada**: o modelo pyannote exige aceite de
  termos no Hugging Face e `HF_TOKEN`, ainda não configurados. A lógica de
  atribuição e de rótulos globais está coberta por testes com dados simulados.

## Recuperação de evidências (linha de base lexical)

19. **`LexicalRetriever` (BM25, biblioteca padrão)** lê os trechos limpos de
    `scripts/preparar_fontes_rag.py` e implementa `Retriever`. Não substitui a
    busca vetorial prevista (BGE-M3 + Qdrant, #23, #24, #33): é a linha de base
    para compará-la e a alternativa quando não houver índice. A troca não
    altera o restante do pipeline.
20. **Rastreabilidade (RN08):** cada `Evidence` traz instituição, documento,
    ano e DOI em `source`, e seção e páginas em `reference`.
21. **Doses fora da recuperação (RN13/RN14):** os 162 trechos marcados com
    `tem_posologia` não são recuperados por padrão (`--incluir-posologia`
    altera isso). Também ficam de fora trechos com menos de 200 caracteres.
22. **Diversidade:** no máximo 2 trechos por documento e ao menos 2 termos
    distintos em comum com a consulta, porque as diretrizes se sobrepõem em parte.
23. **Verificação (12/2026):** na consulta simulada de cardiologia, com
    `--sempre-recuperar`, as evidências vieram com fonte e página. Para
    "aperto no peito", dois dos três trechos eram pertinentes (história clínica
    e diagnóstico diferencial da angina). Para o bloco de fatores de risco, os
    trechos foram só parcialmente úteis. A busca lexical depende de os termos da
    consulta (fala do paciente) aparecerem no texto das diretrizes (linguagem
    técnica), o que limita o resultado. Isso motiva a busca vetorial.
24. **Achado:** com `llama3.2:3b`, a decisão de relevância devolveu
    `necessita_evidencias = false` nos blocos relevantes, e então a recuperação
    contextual não era acionada. Por isso existe `--sempre-recuperar`. O
    critério para acionar a recuperação precisa ser revisto na etapa de prompt
    (03/27).

## Escopo clínico

O sistema apoia consultas médicas. Em 11/12/2026 o escopo clínico da base de
conhecimento e dos cenários de teste foi definido como **cardiologia**
(hipertensão, dislipidemias, doença coronariana, dor torácica, fibrilação atrial
e insuficiência cardíaca). A arquitetura não muda: o escopo afeta o léxico de
palavras-chave, as consultas simuladas e as fontes do RAG. Os termos gerais do
léxico foram mantidos. A decisão aguarda confirmação da orientação.

## Pendências que dependem de decisões ou recursos externos

| Item | Dependência |
|---|---|
| Diarização real com pyannote | Aceite dos termos do modelo no Hugging Face e `HF_TOKEN` (ação do pesquisador) |
| Testes e ajustes do STT: WER, DER, latência, escolha do tamanho do modelo, calibração da fragmentação | Cronograma 12/26 (jiwer, pyannote.metrics) |
| Associação falante → papel (médico/paciente) | Interface de usuário (06/27, CSU01) |
| Modelo de linguagem especializado em domínio médico | Seleção e verificação de viabilidade local (05/27) |
| Base de conhecimento de cardiologia (acervo curado de diretrizes da SBC, ver [FONTES_RAG.md](FONTES_RAG.md)) com BGE-M3 + Sentence Transformers + Qdrant | Fontes coletadas, convertidas e limpas; busca lexical pronta. Faltam estratégia de chunking (#22), embeddings (#23) e banco vetorial (#24) |
| Léxico de palavras-chave clínicas (ampliado com termos de cardiologia) | Revisão por profissional de saúde (02/27) |
| Calibração de limiares de blocos e seleção | Testes com cenários simulados (12/26, 08/27) |
| Interface de usuário não intrusiva | Etapa 06/27 |
| Avaliação de qualidade dos insights | Validação com especialistas em cenários simulados (08/27) |

## Observações sobre os modelos

Execuções com `llama3` (8B, uso geral, padrão anterior) mostraram que o modelo tende a propor
hipóteses amplas e, sem instrução explícita, a repetir informações do contexto
anterior como se fossem do bloco atual — motivo da exigência de citação literal
para relatos. Isso reforça a necessidade da etapa de seleção do modelo médico.

Primeira execução com `llama3.2:3b` (padrão atual, via `ollama-python`) na
consulta simulada: tempo total de ~77 s, contra ~165 s do `llama3` 8B, com as
mesmas decisões de relevância. Comportamentos observados no 3B, já
contidos pelas salvaguardas:

- cita ids de evidência inexistentes ("1", "2"), que são descartados e
  registrados como aviso (RN08);
- frequentemente omite o campo `trecho` e coloca a citação literal em
  `conteudo`. Esse caso é aceito apenas quando o texto existe literalmente no
  bloco;
- trata perguntas do médico como "relato". A citação é verdadeira, mas o
  item não é um relato do paciente. Esse ponto entra no refinamento do
  prompt (03/27).
