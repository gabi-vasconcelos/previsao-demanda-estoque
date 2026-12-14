"""Estoque de segurança e simulação de política de reposição.

Política (revisão semanal, "order-up-to"): toda semana, o estoque-alvo é

    S = previsão_da_semana * lead_time + z * sigma * sqrt(lead_time)

onde sigma é o desvio do erro de previsão da própria série (medido só em rodadas ANTERIORES,
sem olhar o futuro) e z vem do nível de serviço desejado (95% -> z = 1,645). O pedido é a
diferença entre S e o que já temos (estoque + pedidos a caminho) e chega `lead_time` semanas depois.
Venda sem estoque é perdida (não vira pendência).

É uma simplificação de propósito: serve para comparar previsões em termos de negócio
(estoque médio x nível de serviço), não para dimensionar o estoque de uma fábrica de verdade.
"""
from __future__ import annotations

from collections import deque
from statistics import NormalDist

import numpy as np
import pandas as pd

from . import config


def z_do_servico(nivel: float) -> float:
    return NormalDist().inv_cdf(nivel)


def simular_serie(real: np.ndarray, previsto: np.ndarray, sigma: np.ndarray,
                  z: float, lead_time: int = config.LEAD_TIME) -> dict:
    """Simula semana a semana uma série. Todos os vetores têm o mesmo tamanho (semanas)."""
    real = np.asarray(real, float)
    previsto = np.asarray(previsto, float)
    sigma = np.asarray(sigma, float)
    protecao = max(lead_time, 1)      # semanas de demanda que o estoque-alvo precisa cobrir
    alvo = previsto * protecao + z * sigma * np.sqrt(protecao)
    em_estoque = alvo[0]
    a_caminho = deque([previsto[0]] * lead_time)     # começa em regime, sem falta artificial
    vendido = perdido = soma_estoque = 0.0
    semanas_ruptura = 0
    for t in range(len(real)):
        if lead_time:
            em_estoque += a_caminho.popleft()        # chega o pedido feito há `lead_time` semanas
        vendeu = min(em_estoque, real[t])
        em_estoque -= vendeu
        vendido += vendeu
        perdido += real[t] - vendeu
        semanas_ruptura += int(real[t] > vendeu + 1e-9)
        soma_estoque += em_estoque
        pedido = max(0.0, alvo[t] - (em_estoque + sum(a_caminho)))
        if lead_time:
            a_caminho.append(pedido)
        else:
            em_estoque += pedido
    n = len(real)
    return {"vendido": vendido, "perdido": perdido, "estoque_medio": soma_estoque / n,
            "semanas_ruptura": semanas_ruptura, "semanas": n}


def sigma_por_rodada(prev: pd.DataFrame, modelo: str) -> pd.DataFrame:
    """Desvio do erro (raiz do erro quadrático médio) de cada série, usando só rodadas anteriores.

    Devolve colunas: rodada, serie, sigma. A rodada 1 não tem passado, então fica de fora.
    """
    base = prev[prev["modelo"] == modelo].copy()
    base["erro2"] = (base["previsto"] - base["real"]) ** 2
    saida = []
    for rodada in sorted(base["rodada"].unique())[1:]:
        passado = base[base["rodada"] < rodada]
        s = np.sqrt(passado.groupby("serie")["erro2"].mean()).rename("sigma").reset_index()
        s["rodada"] = rodada
        saida.append(s)
    return pd.concat(saida, ignore_index=True)


def simular(prev: pd.DataFrame, modelo: str, nivel_servico: float = config.NIVEL_SERVICO,
            lead_time: int = config.LEAD_TIME) -> dict:
    """Simula todas as séries nas rodadas 2..N e soma os resultados."""
    z = z_do_servico(nivel_servico)
    sig = sigma_por_rodada(prev, modelo)
    base = prev[(prev["modelo"] == modelo) & (prev["rodada"] >= 2)]
    base = base.merge(sig, on=["rodada", "serie"], how="left")
    base = base.sort_values(["serie", "semana"])
    total = {"vendido": 0.0, "perdido": 0.0, "estoque_medio": 0.0, "semanas_ruptura": 0, "serie_semanas": 0}
    for _, g in base.groupby("serie"):
        r = simular_serie(g["real"].to_numpy(), g["previsto"].to_numpy(), g["sigma"].to_numpy(), z, lead_time)
        total["vendido"] += r["vendido"]
        total["perdido"] += r["perdido"]
        total["estoque_medio"] += r["estoque_medio"]
        total["semanas_ruptura"] += r["semanas_ruptura"]
        total["serie_semanas"] += r["semanas"]
    demanda = total["vendido"] + total["perdido"]
    return {"modelo": modelo, "nivel_servico_alvo": nivel_servico,
            "taxa_atendimento": total["vendido"] / demanda,
            "estoque_medio_unid": total["estoque_medio"],
            "pct_semanas_com_ruptura": total["semanas_ruptura"] / total["serie_semanas"]}


def comparar(prev: pd.DataFrame, niveis=config.NIVEIS_SENSIBILIDADE) -> pd.DataFrame:
    linhas = [simular(prev, m, n) for m in prev["modelo"].unique() for n in niveis]
    return pd.DataFrame(linhas)
