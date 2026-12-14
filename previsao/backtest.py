"""Teste com janela deslizante (rolling origin).

Em vez de separar uma única fatia de teste, repetimos várias vezes o que o planejamento faz
na vida real: "estamos na semana X, só sei o passado, preciso prever as próximas 8 semanas".
Depois comparamos com o que realmente vendeu e avançamos 8 semanas.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config, metricas, modelos


@dataclass
class Dados:
    semanas: pd.DatetimeIndex
    series: list[str]              # "loja | sku"
    y: np.ndarray                  # (T, S) unidades por semana
    promo: np.ndarray
    preco: np.ndarray
    cat_codigo: np.ndarray         # (S,)
    categorias: list[str]          # nome da categoria de cada série
    skus: list[str]
    lojas: list[str]


def preparar(semanal: pd.DataFrame) -> Dados:
    """Transforma a tabela semanal (formato longo) em matrizes semanas x séries."""
    semanal = semanal.copy()
    semanal["serie"] = semanal["loja"] + " | " + semanal["sku"]
    y = semanal.pivot(index="semana", columns="serie", values="unidades").sort_index()
    if y.isna().any().any():
        raise ValueError("Há semanas faltando em alguma série; confira os dados de entrada.")
    promo = semanal.pivot(index="semana", columns="serie", values="promo").reindex_like(y)
    preco = semanal.pivot(index="semana", columns="serie", values="preco").reindex_like(y)
    info = semanal.drop_duplicates("serie").set_index("serie").reindex(y.columns)
    cats = sorted(info["categoria"].unique())
    return Dados(
        semanas=pd.DatetimeIndex(y.index), series=list(y.columns),
        y=y.to_numpy(float), promo=promo.to_numpy(float), preco=preco.to_numpy(float),
        cat_codigo=info["categoria"].map({c: i for i, c in enumerate(cats)}).to_numpy(float),
        categorias=info["categoria"].tolist(), skus=info["sku"].tolist(), lojas=info["loja"].tolist())


def origens(n_semanas: int) -> list[int]:
    """Posições (índice da última semana conhecida) de cada rodada."""
    ultima = n_semanas - 1
    primeira = ultima - config.HORIZONTE * config.N_RODADAS
    return [primeira + config.HORIZONTE * k for k in range(config.N_RODADAS)]


def rodar(dados: Dados, nomes_modelos=None, verboso: bool = True) -> pd.DataFrame:
    """Roda todos os modelos em todas as rodadas. Devolve uma linha por (rodada, série, semana, modelo)."""
    nomes_modelos = nomes_modelos or list(modelos.MODELOS)
    linhas = []
    for rodada, origem in enumerate(origens(len(dados.semanas)), start=1):
        alvo = np.arange(origem + 1, origem + 1 + config.HORIZONTE)
        real = dados.y[alvo]
        for nome in nomes_modelos:
            if verboso:
                print(f"  rodada {rodada}/{config.N_RODADAS} - {nome}", flush=True)
            prev = modelos.MODELOS[nome](dados, origem)
            if prev.shape != real.shape:
                raise ValueError(f"{nome}: formato {prev.shape} diferente do real {real.shape}")
            h = np.repeat(np.arange(1, config.HORIZONTE + 1)[:, None], real.shape[1], axis=1)
            linhas.append(pd.DataFrame({
                "rodada": rodada, "modelo": nome,
                "semana": np.repeat(dados.semanas[alvo].to_numpy()[:, None], real.shape[1], axis=1).ravel(),
                "serie": np.tile(np.array(dados.series), config.HORIZONTE),
                "categoria": np.tile(np.array(dados.categorias), config.HORIZONTE),
                "horizonte": h.ravel(), "real": real.ravel(), "previsto": prev.ravel()}))
    return pd.concat(linhas, ignore_index=True)


def resumo(prev: pd.DataFrame, por=("modelo",)) -> pd.DataFrame:
    """WAPE e viés agrupados."""
    def agrega(g):
        return pd.Series({"WAPE": metricas.wape(g["real"], g["previsto"]),
                          "Viés": metricas.vies(g["real"], g["previsto"])})
    return prev.groupby(list(por)).apply(agrega, include_groups=False).reset_index()


def melhor_modelo(prev: pd.DataFrame) -> str:
    """Escolhe o modelo com menor WAPE só na rodada 1.

    As rodadas seguintes ficam "limpas" para a simulação de estoque: a escolha do modelo
    não olhou para elas.
    """
    r1 = prev[prev["rodada"] == 1]
    r = resumo(r1).sort_values("WAPE")
    return str(r.iloc[0]["modelo"])
