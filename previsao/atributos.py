"""Atributos (features) do modelo de machine learning.

Regra de ouro: para prever a semana t, só vale usar o que já se sabia na semana de origem
(t - horizonte). Por isso todos os atrasos (lags) são >= horizonte. Também usamos o que
é conhecido com antecedência: promoção, preço e calendário.
"""
from __future__ import annotations

import warnings

import numpy as np

LAGS_EXTRA = (13, 26, 52)  # além dos lags de H a H+3


def nomes(horizonte: int) -> list[str]:
    lags = list(range(horizonte, horizonte + 4)) + list(LAGS_EXTRA)
    return ([f"lag_{k}" for k in lags]
            + ["media_4sem", "media_13sem", "ano_anterior_media3", "promo", "promo_ano_anterior",
               "preco_relativo", "sem_sin", "sem_cos", "categoria"])


def _deslocar(y: np.ndarray, k: int) -> np.ndarray:
    """Valor de k semanas atrás para cada semana (NaN quando não existe)."""
    saida = np.full_like(y, np.nan, dtype=float)
    if k < y.shape[0]:
        saida[k:] = y[:y.shape[0] - k]
    return saida


def _media_movel_atrasada(y: np.ndarray, janela: int, atraso: int) -> np.ndarray:
    """Média das `janela` semanas que terminam `atraso` semanas antes de cada semana."""
    colunas = [_deslocar(y, atraso + j) for j in range(janela)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # início da série: janela toda vazia -> NaN
        return np.nanmean(np.stack(colunas), axis=0)


def montar(y, promo, preco, semanas, categorias, escala, preco_medio, horizonte):
    """Devolve X com shape (T, S, n_atributos), já dividido pela escala de cada série.

    y, promo, preco: arrays (T semanas, S séries). semanas: DatetimeIndex de tamanho T.
    categorias: array (S,) com o código da categoria. escala/preco_medio: arrays (S,).
    """
    T, S = y.shape
    y_rel = y / escala
    cols = []
    for k in list(range(horizonte, horizonte + 4)) + list(LAGS_EXTRA):
        cols.append(_deslocar(y_rel, k))
    cols.append(_media_movel_atrasada(y_rel, 4, horizonte))
    cols.append(_media_movel_atrasada(y_rel, 13, horizonte))
    cols.append(_media_movel_atrasada(y_rel, 3, 51))        # semanas t-53..t-51 (ano anterior)
    cols.append(promo.astype(float))
    cols.append(_deslocar(promo.astype(float), 52))
    cols.append(preco / preco_medio)
    sem = np.asarray(semanas.isocalendar().week, dtype=float)[:, None] * np.ones((1, S))
    cols.append(np.sin(2 * np.pi * sem / 52.18))
    cols.append(np.cos(2 * np.pi * sem / 52.18))
    cols.append(np.ones((T, 1)) * categorias[None, :])
    return np.stack(cols, axis=-1)
