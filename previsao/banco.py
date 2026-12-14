"""Camada SQL: carrega o CSV num banco SQLite e roda as consultas da pasta sql/."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from . import config


def conectar(csv: Path | None = None) -> sqlite3.Connection:
    csv = csv or (config.DADOS / "vendas_diarias.csv")
    df = pd.read_csv(csv)
    faltando = {"data", "loja", "sku", "categoria", "unidades", "preco", "promo"} - set(df.columns)
    if faltando:
        raise ValueError(f"CSV sem as colunas: {sorted(faltando)}")
    con = sqlite3.connect(":memory:")
    df.to_sql("vendas_diarias", con, index=False)
    return con


def _consulta(nome: str) -> str:
    return (config.SQL / nome).read_text(encoding="utf-8")


def semanal(con: sqlite3.Connection) -> pd.DataFrame:
    df = pd.read_sql_query(_consulta("01_semanal.sql"), con, parse_dates=["semana"])
    return df


def curva_abc(con: sqlite3.Connection, corte: str) -> pd.DataFrame:
    return pd.read_sql_query(_consulta("02_curva_abc.sql"), con, params={"corte": corte})


def qualidade(con: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(_consulta("03_qualidade.sql"), con)
