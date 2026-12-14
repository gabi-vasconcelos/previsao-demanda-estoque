"""Modelos de previsão. Todos têm a mesma assinatura:

    prever_xxx(dados, origem) -> array (HORIZONTE, S) com a previsão das semanas origem+1..origem+H

`dados` é o objeto com as matrizes y, promo, preco etc. (veja backtest.Dados) e `origem` é a
posição da última semana conhecida. Nada depois de `origem` pode ser usado para prever.
"""
from __future__ import annotations

import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor

from . import atributos, config


def prever_media_movel(dados, origem: int) -> np.ndarray:
    """Baseline 1: repete a média das últimas 4 semanas."""
    nivel = dados.y[origem - 3:origem + 1].mean(axis=0)
    return np.tile(nivel, (config.HORIZONTE, 1))


def prever_sazonal_ingenuo(dados, origem: int) -> np.ndarray:
    """Baseline 2: repete a mesma semana do ano anterior (52 semanas atrás)."""
    alvo = np.arange(origem + 1, origem + 1 + config.HORIZONTE)
    return dados.y[alvo - 52]


def _holt_winters_serie(y: np.ndarray, horizonte: int) -> np.ndarray:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ajuste = ExponentialSmoothing(y, trend=None, seasonal="add", seasonal_periods=52,
                                          initialization_method="heuristic").fit()
            previsao = ajuste.forecast(horizonte)
            if not np.all(np.isfinite(previsao)):
                raise ValueError("previsão inválida")
        except Exception:
            previsao = np.full(horizonte, y[-4:].mean())  # plano B: média móvel
    return np.clip(previsao, 0, None)


def prever_holt_winters(dados, origem: int) -> np.ndarray:
    """Modelo estatístico: suavização exponencial com sazonalidade anual (Holt-Winters),
    ajustado separadamente em cada série."""
    historico = dados.y[:origem + 1]
    resultado = Parallel(n_jobs=2)(
        delayed(_holt_winters_serie)(historico[:, j], config.HORIZONTE)
        for j in range(historico.shape[1]))
    return np.stack(resultado, axis=1)


def prever_gbm(dados, origem: int) -> np.ndarray:
    """Machine learning: um único modelo (gradient boosting) para todas as séries.

    Aprende com atrasos das vendas, médias móveis, promoção, preço e calendário.
    """
    H = config.HORIZONTE
    escala = dados.y[:origem + 1].mean(axis=0)
    escala = np.where(escala > 0, escala, 1.0)
    preco_medio = dados.preco[:origem + 1].mean(axis=0)
    X = atributos.montar(dados.y, dados.promo, dados.preco, dados.semanas, dados.cat_codigo,
                         escala, preco_medio, H)                       # (T, S, F)
    alvo = dados.y / escala
    primeira = 53                                                       # exige o lag de 52 semanas
    X_treino = X[primeira:origem + 1].reshape(-1, X.shape[-1])
    y_treino = alvo[primeira:origem + 1].reshape(-1)
    modelo = HistGradientBoostingRegressor(
        max_iter=250, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.0, categorical_features=[X.shape[-1] - 1],
        random_state=config.SEMENTE)
    modelo.fit(X_treino, y_treino)
    X_prev = X[origem + 1:origem + 1 + H].reshape(-1, X.shape[-1])
    previsao = modelo.predict(X_prev).reshape(H, -1) * escala
    return np.clip(previsao, 0, None)


MODELOS = {
    "Média móvel 4 sem": prever_media_movel,
    "Sazonal ingênuo": prever_sazonal_ingenuo,
    "Holt-Winters": prever_holt_winters,
    "Gradient boosting": prever_gbm,
}
