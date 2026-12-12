import importlib.util
import unittest
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "preparar_fontes_rag.py"
_spec = importlib.util.spec_from_file_location("preparar_fontes_rag", _SCRIPT)
prep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prep)

TITULO = "Diretriz Brasileira de Hipertensão Arterial – 2025"


class LimpezaTests(unittest.TestCase):
    def test_remove_cabecalhos_e_rodapes(self):
        pagina = "\n".join(
            [
                "Brandão et al.",
                f"**{TITULO}**",
                "Diretrizes",
                "Texto clínico relevante sobre o diagnóstico.",
                "**117** Arq Bras Cardiol. 2025; 122(9):e20250624",
                "117",
            ]
        )
        linhas = [l for l in prep.limpar_pagina(pagina, TITULO) if l.strip()]
        self.assertEqual(linhas, ["Texto clínico relevante sobre o diagnóstico."])

    def test_remove_cabecalho_corrido_cortado(self):
        pagina = "**Rached et al. Diretriz Brasileira de Dislip\nTexto."
        self.assertEqual([l for l in prep.limpar_pagina(pagina, TITULO) if l.strip()], ["Texto."])

    def test_preserva_tabela(self):
        tabela = "|PA normal|< 120|e|< 80|"
        self.assertIn(tabela, prep.limpar_pagina(tabela, TITULO))


class PosologiaTests(unittest.TestCase):
    def test_detecta_dose(self):
        for texto in ["atorvastatina 40 mg ao dia", "dose inicial de 2,5 mg", "10 mg/dia", "5 mcg/kg"]:
            self.assertTrue(prep.POSOLOGIA.search(texto), texto)

    def test_nao_marca_valores_clinicos(self):
        for texto in ["PAS ≥ 140 mmHg e PAD ≥ 90 mmHg", "LDL-c < 70 mg/dL", "idade de 65 anos"]:
            self.assertIsNone(prep.POSOLOGIA.search(texto), texto)

    def test_referencias(self):
        self.assertTrue(prep.REFERENCIAS.match("## **Referências**"))
        self.assertFalse(prep.REFERENCIAS.match("Referências cruzadas entre as tabelas"))


if __name__ == "__main__":
    unittest.main()
