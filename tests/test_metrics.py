import unittest

from src.data_prep import load_clean_data
from src.metrics import (
    calcular_clientes_unicos,
    calcular_receita_media_por_cliente,
    calcular_receita_mensal,
    calcular_receita_total,
    calcular_taxa_cancelamento,
    calcular_ticket_medio,
    calcular_top_cidades,
    calcular_total_pedidos,
)


class TestMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_clean_data()

    def test_clean_data_loaded(self):
        self.assertGreater(len(self.df), 0)
        self.assertIn("receita", self.df.columns)
        self.assertTrue(self.df["status"].isin(["concluido", "cancelado"]).all())

    def test_core_metrics(self):
        receita = calcular_receita_total(self.df)
        pedidos = calcular_total_pedidos(self.df)
        ticket = calcular_ticket_medio(self.df)
        clientes = calcular_clientes_unicos(self.df)
        cancelamento = calcular_taxa_cancelamento(self.df)
        receita_cliente = calcular_receita_media_por_cliente(self.df)

        self.assertGreater(receita, 0)
        self.assertGreater(pedidos, 0)
        self.assertAlmostEqual(ticket, round(receita / pedidos, 2), places=2)
        self.assertGreater(clientes, 0)
        self.assertGreaterEqual(cancelamento, 0.0)
        self.assertLessEqual(cancelamento, 100.0)
        self.assertAlmostEqual(receita_cliente, round(receita / clientes, 2), places=2)

    def test_charts_data(self):
        mensal = calcular_receita_mensal(self.df)
        cidades = calcular_top_cidades(self.df, top_n=5)

        self.assertFalse(mensal.empty)
        self.assertEqual(len(cidades), 5)


if __name__ == "__main__":
    unittest.main()
