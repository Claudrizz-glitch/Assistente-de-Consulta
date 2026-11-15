# Arquitetura e decisões técnicas

Fonte autoritativa de requisitos: **Projeto de Pesquisa** (PIBITI). Este
documento registra como cada requisito foi traduzido em código e o que
permanece em aberto.

## Rastreabilidade requisito → implementação

| Projeto de Pesquisa | Implementação |
|---|---|
| (a) Captura de áudio | Não implementado — tecnologia não selecionada |
| (b) STT local contínuo, múltiplos interlocutores | `transcription.TranscriptSource` (contrato: segmentos com interlocutor e tempo) |
| (c) Limpeza: ruídos, repetição, fragmentação | `processing.cleaning.TextCleaner` |
| (d) Blocos por pausa, tamanho, tempo e palavras-chave | `processing.segmentation.BlockBuilder` + `processing.keywords.KeywordDetector` |
| Critérios limitantes de envio ao LLM (custo e contexto) | `processing.selection.SelectionPolicy` |
| (e) Bloco com palavra-chave → LLM de decisão | `analysis.relevance.RelevanceClassifier` |
| 04/27 Base de conhecimento e RAG local | `retrieval.Retriever` (contrato), `NullRetriever` |
| (f) Insights com LLM de domínio médico | `analysis.insights.InsightGenerator` |
| 06/27 Interface de usuário | Não implementado (etapa futura); CLI apenas para desenvolvimento |
| Avaliação em cenários simulados | `transcription.SimulatedTranscriptSource`, `exemplos/` e registro JSON do pipeline |

## Decisões técnicas tomadas

1. **Somente biblioteca padrão.** Nenhuma dependência externa foi necessária
   nesta etapa, em linha com a priorização de ferramentas gratuitas, abertas e
   leves. Testes usam `unittest`.
2. **Ollama via API HTTP local** (`/api/generate`) em vez de `ollama run` por
   subprocesso (protótipo). Motivo: saída JSON estruturada (`format: json`),
   temperatura 0 para reprodutibilidade e erros tratáveis. Continua 100% local.
3. **Modelo padrão `llama3`** para relevância e insights, por ser o modelo da
   família Llama já instalado. Configurável por variável de ambiente; não
   representa a seleção final do modelo médico.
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

## Pendências que dependem de decisões ou recursos externos

| Item | Dependência |
|---|---|
| Captura de áudio e motor de STT local com diarização | Seleção de tecnologia (cronograma 10/26–11/26) e testes de desempenho no hardware disponível (12/26) |
| Modelo de linguagem especializado em domínio médico | Seleção e verificação de viabilidade local (05/27) |
| Base de conhecimento médica, indexação e banco vetorial | Escolha de fontes com licença compatível e tecnologia de recuperação (04/27) |
| Léxico de palavras-chave clínicas | Revisão por profissional de saúde (02/27) |
| Calibração de limiares de blocos e seleção | Testes com cenários simulados (12/26, 08/27) |
| Interface de usuário não intrusiva | Etapa 06/27 |
| Avaliação de qualidade dos insights | Validação com especialistas em cenários simulados (08/27) |

## Observação sobre o modelo atual

Execuções com `llama3` (8B, uso geral) mostraram que o modelo tende a propor
hipóteses amplas e, sem instrução explícita, a repetir informações do contexto
anterior como se fossem do bloco atual — motivo da exigência de citação literal
para relatos. Isso reforça a necessidade da etapa de seleção do modelo médico.
