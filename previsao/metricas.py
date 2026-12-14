"""Métricas de erro de previsão.

WAPE (erro percentual absoluto ponderado) = soma dos erros absolutos / soma das vendas reais.
É a métrica mais usada em planejamento de demanda porque não quebra quando a venda de uma
semana é zero (o MAPE divide por zero) e dá mais peso aos itens que vendem mais.
Viés = (previsto - real) / real no total. Positivo = prevê demais (sobra estoque);
negativo = prevê de menos (falta produto).
"""
from __future__ import annotations

import numpy as np


def wape(real, previsto) -> float:
    real = np.asarray(real, dtype=float)
    previsto = np.asarray(previsto, dtype=float)
    total = real.sum()
    if total == 0:
        return float("nan")
    return float(np.abs(previsto - real).sum() / total)


def vies(real, previsto) -> float:
    real = np.asarray(real, dtype=float)
    previsto = np.asarray(previsto, dtype=float)
    total = real.sum()
    if total == 0:
        return float("nan")
    return float((previsto - real).sum() / total)
