import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from previsao import backtest, banco, dados as gerador  # noqa: E402


@pytest.fixture(scope="session")
def csv_vendas(tmp_path_factory):
    caminho = tmp_path_factory.mktemp("dados") / "vendas.csv"
    gerador.gravar(gerador.gerar(), caminho)
    return caminho


@pytest.fixture(scope="session")
def con(csv_vendas):
    return banco.conectar(csv_vendas)


@pytest.fixture(scope="session")
def dados(con):
    return backtest.preparar(banco.semanal(con))
