# Protótipo inicial

`chamallm.py` e `test_with_symptoms.json` são o primeiro protótipo do projeto,
mantidos sem alterações como registro histórico. Ele validou a chamada local ao
Ollama (`llama3`) acionada por palavra-chave (`symptom`).

```powershell
Get-Content prototipos/test_with_symptoms.json | python prototipos/chamallm.py
```

A funcionalidade foi incorporada e ampliada no pacote `assistente_consulta`
(detecção por léxico configurável, decisão de relevância, salvaguardas
clínicas). Observação: o prompt do protótipo pede "possible diagnosis", o que
contraria a restrição de não realizar diagnósticos; o pacote novo não
reproduz esse comportamento.
