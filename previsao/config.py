"""Parâmetros do projeto em um só lugar."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "data"
SAIDA = RAIZ / "output"
SQL = RAIZ / "sql"

SEMENTE = 42

HORIZONTE = 8            # semanas previstas a cada rodada (o que o planejamento enxerga adiante)
N_RODADAS = 4            # rodadas de teste com janela deslizante (4 x 8 = 32 semanas)
LEAD_TIME = 2            # semanas entre fazer o pedido e o estoque chegar
NIVEL_SERVICO = 0.95     # alvo de nível de serviço para o estoque de segurança
NIVEIS_SENSIBILIDADE = (0.80, 0.90, 0.95, 0.98, 0.99)
