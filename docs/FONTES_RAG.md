# Fontes para o RAG (escopo: cardiologia)

Rascunho de 11/12/2026 para as tarefas #18 a #21 (identificar, coletar,
converter e limpar fontes).

Os documentos foram baixados e convertidos para texto em `saidas/fontes_rag/`
(pasta ignorada pelo Git: o repositório é público e as licenças variam). Só esta
lista e os metadados vão para o repositório.

## Escopo e critérios

- Escopo: cardiologia, apenas material técnico usado em consulta (critérios
  diagnósticos, estratificação de risco, diretrizes de conduta clínica).
- Fonte institucional com título, edição e data identificáveis; acesso público.
- Documento consolidado e completo, em português e vigente. Poucos documentos,
  para manter a base controlável.
- Metadados a guardar por documento: título, instituição ou autoria, data ou
  versão, seção e URL.

## Primeira leva (6 diretrizes da SBC)

Todas publicadas pela Sociedade Brasileira de Cardiologia nos Arquivos
Brasileiros de Cardiologia, baixadas dos PDFs oficiais em abccardiol.org.

| # | Diretriz | Tema | PDF | Texto |
|---|---|---|---|---|
| 1 | Diretriz Brasileira de Hipertensão Arterial 2025 | Hipertensão | 7,8 MB | ~98 mil palavras |
| 2 | Diretriz Brasileira de Dislipidemias e Prevenção da Aterosclerose 2025 | Dislipidemias, risco cardiovascular | 3,9 MB | ~75 mil |
| 3 | Diretriz de Síndrome Coronariana Crônica 2025 | Doença coronariana crônica | 7,9 MB | ~90 mil |
| 4 | Diretriz Brasileira de Atendimento à Dor Torácica na Unidade de Emergência 2025 | Dor torácica, síndrome coronariana aguda | 4,4 MB | ~48 mil |
| 5 | Diretriz Brasileira de Fibrilação Atrial 2025 (SOBRAC e SBC) | Arritmia | 9,0 MB | ~78 mil |
| 6 | Diretriz Brasileira de Insuficiência Cardíaca 2026 (DEIC/SBC) | Insuficiência cardíaca | 6,3 MB | ~120 mil |

Total bruto: cerca de 508 mil palavras. Após a limpeza (#21): 1.271 trechos e
cerca de 327 mil palavras, em `saidas/fontes_rag/limpo/` (um arquivo JSONL por
diretriz, com documento, instituição, ano, DOI, URL, seção, páginas e texto).

### Avaliação como fonte de RAG (11/12/2026)

Critérios: autoridade, vigência, licença, cobertura de diagnóstico e risco,
estrutura recuperável (títulos, tabelas, força da recomendação) e qualidade da
extração. A avaliação usou a estrutura de capítulos, as métricas dos textos e
leitura de trechos de cada diretriz; os documentos não foram lidos integralmente.

| Diretriz | Utilidade para consulta | Pontos de atenção | Veredito |
|---|---|---|---|
| Dor torácica na emergência 2025 | Muito alta: triagem, ECG, troponina, escores (HEART), rota diagnóstica. Só 1 trecho com posologia | Parte final trata de implantação de unidades de dor torácica (gestão) | Boa fonte, prioridade 1 |
| Hipertensão arterial 2025 | Alta: medida, diagnóstico e classificação da PA, estratificação de risco, crise hipertensiva | A tabela de classificação mostra "110" sem o "≥" (PAD, estágio 3); conferir no PDF. Capítulo de perspectivas e SUS têm pouco valor clínico | Boa fonte |
| Dislipidemias e prevenção da aterosclerose 2025 | Alta: perfil lipídico, estratificação de risco, metas; recomendações com força e certeza da evidência | Muitos trechos farmacológicos (35 com posologia) | Boa fonte |
| Síndrome coronariana crônica 2025 | Alta: probabilidade pré-teste, testes diagnósticos, classe e nível de evidência | Capítulos de procedimentos invasivos e terapias (neuromodulação, ondas de choque) têm pouco uso em consulta | Boa fonte |
| Insuficiência cardíaca 2026 | Alta: definição, diagnóstico, exames, classificação | Maior documento (79 mil palavras); o tratamento da IC crônica (90 trechos) é quase todo farmacológico | Boa fonte, com filtro de fármacos |
| Fibrilação atrial 2025 | Média: definição, classificação, diagnóstico, escores de risco tromboembólico | Ablação e cirurgia ocupam 35 dos 166 trechos | Boa fonte, prioridade menor |

Pontos comuns: todas são da SBC, em português, recentes (2025 e 2026), de acesso
aberto com licença Creative Commons de atribuição, e têm DOI. A extração com
`pymupdf4llm` preserva títulos e tabelas em Markdown. A extração em modo de
leitura simples (`pdftotext`) misturava as colunas e perdia as tabelas, por isso
não foi usada.

Riscos que a base traz para o projeto:

- **Conduta e fármacos.** Diretrizes recomendam tratamento. O sistema só pode citá-las como
  evidência ("a diretriz X recomenda…") e nunca como orientação ao médico (RN13,
  RN14). Por isso 162 trechos (13%) com doses ficam marcados com
  `tem_posologia` e o recuperador deve excluí-los ou usá-los só como contexto.
- **Sobreposição.** Hipertensão, dislipidemias e síndrome coronariana crônica
  repetem temas. A rastreabilidade por documento e seção resolve a citação, mas
  a recuperação pode devolver trechos parecidos de diretrizes diferentes.
- **Vigência.** Conferir a edição vigente a cada nova publicação da SBC.

### Resultado da limpeza (#21)

Script: `scripts/preparar_fontes_rag.py` (com testes em `tests/test_fontes_rag.py`).
Remove cabeçalhos e rodapés, lista de referências bibliográficas, sumário,
autores e declarações de conflito de interesse; mantém tabelas; marca posologia.

| Diretriz | Trechos | Palavras | Com posologia |
|---|---|---|---|
| Hipertensão 2025 | 271 | 61.141 | 27 |
| Dislipidemias 2025 | 215 | 48.317 | 35 |
| Síndrome coronariana crônica 2025 | 208 | 56.284 | 33 |
| Dor torácica 2025 | 115 | 33.631 | 1 |
| Fibrilação atrial 2025 | 166 | 48.940 | 21 |
| Insuficiência cardíaca 2026 | 296 | 78.679 | 45 |

### Reserva (não baixados)

- Diretriz Brasileira de Manejo da Obesidade e Prevenção de Doenças
  Cardiovasculares 2025 (SBC e outras sociedades, ABC 122(9):e20250621): risco
  cardiovascular e obesidade.
- Diretriz de Avaliação Cardiovascular Perioperatória 2024 (SBC).
- Diretriz Brasileira de Reabilitação Cardiovascular 2020 e Diretriz sobre
  Saúde Cardiovascular no Climatério e na Menopausa 2024.
- Diretrizes de valvopatias, cardiomiopatias, arritmias (marca-passo) e
  Chagas: pesquisar a edição vigente antes de incluir.

## Pontos a decidir

1. **Licenças.** Os 6 artigos são de acesso aberto, com licença Creative Commons de
   atribuição (conforme o rodapé de cada PDF). Mesmo assim, o texto fica fora do
   Git por tamanho; só lista e metadados entram no repositório.
2. **Medicamentos e doses (RN13 e RN14).** O projeto não prescreve. Em
   cardiologia isso pesa: as diretrizes têm muitas tabelas de fármacos e doses
   (anti-hipertensivos, antitrombóticos, estatinas, antiarrítmicos). Na limpeza,
   marcar ou excluir essas seções, mantendo critérios diagnósticos e risco.
3. **Mudança de escopo.** Antes era medicina geral (cefaleia, infecções
   respiratórias, dor). Agora é cardiologia. Os cenários de teste do STT, o
   léxico de palavras-chave e as consultas fictícias precisam virar cenários
   cardiológicos (dor torácica, palpitação, dispneia, pressão alta). Confirmar
   com a orientação.
4. **Versões.** A diretriz de insuficiência cardíaca é de 2026; as demais são de
   2025. Registrar a data de acesso (11/12/2026) nos metadados.

## Anexo: candidatas de nutrição (escopo anterior, arquivadas)

Material pesquisado e baixado antes da troca de escopo (Guia Alimentar do
Ministério da Saúde, PCDT de Sobrepeso e Obesidade, posicionamento da ABESO
2022 e capítulo de terapia nutricional da SBD). Fica guardado em
`saidas/fontes_rag/reserva_nutricao/`, fora da leva atual.

### A. Orientação alimentar geral

| # | Documento | Entidade, ano | Verificação | Observação |
|---|---|---|---|---|
| 1 | Guia Alimentar para a População Brasileira, 2ª ed. | Ministério da Saúde, 2014 | parcial | O PDF existe em bvsms.saude.gov.br, mas a ferramenta não conseguiu ler o texto. Licença não confirmada |
| 2 | Guia Alimentar para Crianças Brasileiras Menores de 2 Anos | Ministério da Saúde, 2019 | não confirmada | Há cópias (Fiocruz, Portal de Boas Práticas). O endereço oficial no BVS não foi confirmado |
| 3 | Healthy diet (fact sheet) | OMS, atualizado em 26/01/2026 | confirmada | Licença não confirmada (páginas de permissões não abertas) |
| 4 | Guideline: sugars intake for adults and children | OMS, 2015 | confirmada | A página indica "All rights reserved" |
| 5 | Dietary Guidelines for Americans 2025–2030 | HHS e USDA, jan/2026 | confirmada | Edição reconhecida pelo ODPHP. Há críticas de especialistas de que se afasta do comitê consultivo. Considerar a edição 2020–2025 ou não usar |

### B. Doenças crônicas

| # | Documento | Entidade, ano | Verificação | Observação |
|---|---|---|---|---|
| 6 | PCDT Diabete Melito Tipo 2 | CONITEC, 2026 | parcial | Página criada em 24/02/2026. A busca indica a Portaria SCTIE/MS nº 13/2026, não confirmada na página. Site sob CC BY-ND 3.0 |
| 7 | Diretriz da SBD: Terapia nutricional no pré-diabetes e no DM2; Nutrição no DM1 | Sociedade Brasileira de Diabetes (site "Edição 2026") | confirmada | "Todos os direitos reservados". DM2 com última revisão em 13/10/2022; DM1 de 12/07/2024 |
| 8 | Diretriz Brasileira de Hipertensão Arterial 2025 | SBC, SBH e SBN. Arq Bras Cardiol 2025;122(9):e20250624 | confirmada | DOI 10.36660/abc.20250624. Licença não confirmada |
| 9 | Diretriz Brasileira de Dislipidemias e Prevenção da Aterosclerose 2025 | SBC. Arq Bras Cardiol 2025;122(9):e20250640 | confirmada | DOI 10.36660/abc.20250640. Licença não confirmada |
| 10a | PCDT Sobrepeso e Obesidade em Adultos | Ministério da Saúde | parcial | A busca indica a Portaria SCTIE/MS nº 53/2020. A ferramenta não leu o PDF. Vigência a confirmar |
| 10b | Posicionamento sobre o tratamento nutricional do sobrepeso e da obesidade | ABESO, 2025 | parcial | Listado em abeso.org.br/diretrizes. Conteúdo não lido |
| 10c | Diretriz brasileira baseada em evidências de 2025 para o manejo da obesidade | ABESO e SBC, 2025 | não confirmada | O endereço do PDF na ABESO não foi aberto |

Não usar como fonte principal: Diretrizes Brasileiras de Obesidade 2016
(4ª edição, antiga). Fora do escopo: Diretriz de Tratamento Farmacológico da
Obesidade (ABESO 2026), por tratar de medicamentos e doses.

### C. Condições específicas

| # | Documento | Entidade | Verificação | Observação |
|---|---|---|---|---|
| 11 | PCDT Anemia por Deficiência de Ferro | Ministério da Saúde | parcial | Versão de 2014 (Portaria SAS/MS nº 1.247, pela busca). O endereço antigo do PDF retornou 404. Atualização em consulta pública (CP 98/2024). Vigência a confirmar |
| 12 | PCDT Doença Celíaca | Ministério da Saúde e CONITEC | parcial | **Versões conflitantes:** a página da CONITEC cita a Portaria 1.149/2015, e a busca indica a Portaria Conjunta SAES/SECTICS/MS nº 8/2025. Confirmar qual vigora |
| 13 | PCDT Alergia à Proteína do Leite de Vaca | Ministério da Saúde e CONITEC | não confirmada | Houve consulta pública em 2022. A versão vigente não foi confirmada |
| 14 | Diretriz de transtornos alimentares | ABP, 2026 | não confirmada | Só notícias. Não usar até obter o artigo original |

### D. Avaliação e vigilância nutricional

| # | Documento | Entidade | Verificação | Observação |
|---|---|---|---|---|
| 15 | Protocolos do SISVAN (2008), Manual Operacional do SISVAN (2017) e Guia de Organização da VAN (2022) | Ministério da Saúde | parcial | A página do SISVAN abriu, mas não lista os documentos. O manual encontrado era versão preliminar. O site traz CC BY-ND 3.0 e também "todos os direitos reservados" |

### E. Opcionais (não são texto narrativo)

- **TBCA** (tabela de composição de alimentos), USP e FoRC, versão 7.3 pelas
  notícias. Licença CC BY-NC-ND 4.0 em parte confirmada. É base de dados, e
  exigiria um RAG sobre dados estruturados.
- **TACO** (UNICAMP): não encontrada na pesquisa.
- **Resolução CFN 600/2018** (áreas de atuação do nutricionista): confirmada
  (DOU de 20/04/2018, retificada em 23/05/2018). É norma, não conteúdo técnico;
  serve de contexto sobre o que cabe ao profissional.

