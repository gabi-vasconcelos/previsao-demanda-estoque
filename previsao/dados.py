"""Gera vendas diárias SINTÉTICAS de varejo alimentício e grava em CSV.

Por que sintético? Os dados reais de varejo são privados ou exigem cadastro. Aqui a
"verdade" é conhecida (tendência, sazonalidade, promoções, ruído), então dá para
checar se o pipeline recupera esses padrões. Para usar dados reais, basta um CSV com
as mesmas colunas (veja o README): data, loja, sku, categoria, unidades, preco, promo.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import config

INICIO = date(2022, 1, 3)    # segunda-feira
N_SEMANAS = 208               # 4 anos
LOJAS = ["Loja Centro", "Loja Zona Sul", "Loja Zona Leste"]
PASCOA = [date(2022, 4, 17), date(2023, 4, 9), date(2024, 3, 31), date(2025, 4, 20)]

# categoria -> (descrição do padrão sazonal, nível semanal típico por loja, preço médio)
CATEGORIAS = {
    "Chocolate": dict(nivel=(40, 160), preco=(6, 18)),
    "Café": dict(nivel=(60, 220), preco=(12, 30)),
    "Sorvete": dict(nivel=(30, 140), preco=(8, 25)),
    "Iogurte": dict(nivel=(80, 300), preco=(4, 12)),
    "Cereal": dict(nivel=(8, 90), preco=(7, 16)),
}
SKUS_POR_CATEGORIA = 3
FATOR_DIA_SEMANA = np.array([0.80, 0.85, 0.90, 0.95, 1.10, 1.45, 1.15])  # seg..dom
FATOR_DIA_SEMANA = FATOR_DIA_SEMANA / FATOR_DIA_SEMANA.sum() * 7


def _sazonalidade(categoria: str, semanas: pd.DatetimeIndex) -> np.ndarray:
    """Multiplicador sazonal por semana (média ~1)."""
    doa = semanas.dayofyear.to_numpy()
    if categoria == "Café":            # mais forte no inverno (jun-ago)
        s = 1 + 0.30 * np.cos(2 * np.pi * (doa - 190) / 365.25)
    elif categoria == "Sorvete":       # verão (dez-fev)
        s = 1 + 0.55 * np.cos(2 * np.pi * (doa - 20) / 365.25)
    elif categoria == "Iogurte":
        s = 1 + 0.08 * np.cos(2 * np.pi * (doa - 30) / 365.25)
    elif categoria == "Cereal":        # volta às aulas (fev) e meio do ano
        s = 1 + 0.15 * np.cos(2 * np.pi * (doa - 45) / 365.25)
    else:                              # Chocolate: pico na Páscoa e no Natal
        s = np.ones(len(semanas))
        for p in PASCOA:
            dist = (pd.Timestamp(p) - semanas).days.to_numpy() / 7
            s += np.where((dist >= -0.5) & (dist <= 3.5), 1.4 * np.exp(-dist / 2.0), 0)
        s += np.where(doa >= 340, 0.35, 0)
    return s


def gerar(semente: int = config.SEMENTE) -> pd.DataFrame:
    rng = np.random.default_rng(semente)
    semanas = pd.DatetimeIndex([INICIO + timedelta(weeks=i) for i in range(N_SEMANAS)])
    linhas = []
    for cat, info in CATEGORIAS.items():
        sazonal = _sazonalidade(cat, semanas)
        for i in range(SKUS_POR_CATEGORIA):
            sku = f"{cat[:3].upper()}-{i + 1:02d}"
            preco_base = rng.uniform(*info["preco"])
            for loja in LOJAS:
                nivel = rng.uniform(*info["nivel"])
                tendencia = 1 + rng.uniform(-0.15, 0.35) * np.arange(N_SEMANAS) / N_SEMANAS
                # promoção: ~12% das semanas, em blocos de 1 a 2 semanas
                promo = np.zeros(N_SEMANAS, dtype=int)
                for ini in rng.choice(N_SEMANAS - 2, size=int(N_SEMANAS * 0.07), replace=False):
                    promo[ini:ini + rng.integers(1, 3)] = 1
                desconto = np.where(promo == 1, rng.uniform(0.10, 0.25, N_SEMANAS), 0.0)
                preco = np.round(preco_base * (1 - desconto), 2)
                lift = 1 + 1.6 * desconto                       # elasticidade simples
                ruido = rng.lognormal(0, 0.10, N_SEMANAS)
                mu_semana = nivel * tendencia * sazonal * lift * ruido
                for w, dia0 in enumerate(semanas):
                    mu_dia = mu_semana[w] / 7 * FATOR_DIA_SEMANA
                    vendas = rng.poisson(mu_dia)
                    for d in range(7):
                        linhas.append((dia0 + pd.Timedelta(days=d), loja, sku, cat,
                                       int(vendas[d]), float(preco[w]), int(promo[w])))
    df = pd.DataFrame(linhas, columns=["data", "loja", "sku", "categoria", "unidades", "preco", "promo"])
    return df


def gravar(df: pd.DataFrame, caminho=None):
    caminho = caminho or (config.DADOS / "vendas_diarias.csv")
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=False, date_format="%Y-%m-%d")
    return caminho
