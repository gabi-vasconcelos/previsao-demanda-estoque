import numpy as np

from previsao import atributos, backtest, config, metricas, modelos


def test_wape_valor_conhecido():
    assert metricas.wape([10, 20], [12, 15]) == (2 + 5) / 30


def test_wape_funciona_com_venda_zero_e_nao_quebra_com_total_zero():
    assert metricas.wape([0, 10], [3, 10]) == 3 / 10
    assert np.isnan(metricas.wape([0, 0], [1, 1]))


def test_vies_positivo_quando_preve_demais():
    assert metricas.vies([10, 10], [12, 12]) > 0
    assert metricas.vies([10, 10], [8, 8]) < 0


def test_origens_cobrem_32_semanas_finais_sem_sobrepor():
    o = backtest.origens(208)
    assert len(o) == config.N_RODADAS
    assert o[-1] + config.HORIZONTE == 207              # a última rodada termina na última semana
    assert np.diff(o).tolist() == [config.HORIZONTE] * (config.N_RODADAS - 1)


def test_baselines(dados):
    origem = backtest.origens(len(dados.semanas))[0]
    mm = modelos.prever_media_movel(dados, origem)
    assert mm.shape == (config.HORIZONTE, len(dados.series))
    assert np.allclose(mm[0], dados.y[origem - 3:origem + 1].mean(axis=0))
    sn = modelos.prever_sazonal_ingenuo(dados, origem)
    assert np.allclose(sn[0], dados.y[origem + 1 - 52])


def _alterar_futuro(dados, origem):
    """Cópia dos dados com as vendas depois da origem trocadas por um valor absurdo."""
    import copy
    d2 = copy.deepcopy(dados)
    d2.y[origem + 1:] = 99999.0
    return d2


def test_atributos_nao_olham_o_futuro(dados):
    H = config.HORIZONTE
    origem = backtest.origens(len(dados.semanas))[1]
    escala = dados.y[:origem + 1].mean(axis=0)
    pm = dados.preco[:origem + 1].mean(axis=0)
    X1 = atributos.montar(dados.y, dados.promo, dados.preco, dados.semanas, dados.cat_codigo, escala, pm, H)
    d2 = _alterar_futuro(dados, origem)
    X2 = atributos.montar(d2.y, d2.promo, d2.preco, d2.semanas, d2.cat_codigo, escala, pm, H)
    alvo = slice(origem + 1, origem + 1 + H)
    assert np.allclose(X1[alvo], X2[alvo], equal_nan=True)


def test_todos_os_modelos_ignoram_o_que_vem_depois_da_origem(dados):
    origem = backtest.origens(len(dados.semanas))[1]
    d2 = _alterar_futuro(dados, origem)
    for nome in ("Média móvel 4 sem", "Sazonal ingênuo", "Gradient boosting"):
        a = modelos.MODELOS[nome](dados, origem)
        b = modelos.MODELOS[nome](d2, origem)
        assert np.allclose(a, b), f"{nome} usou dados do futuro"


def test_previsoes_sao_finitas_e_nao_negativas(dados):
    origem = backtest.origens(len(dados.semanas))[0]
    for nome, f in modelos.MODELOS.items():
        p = f(dados, origem)
        assert np.isfinite(p).all() and (p >= 0).all(), nome


def test_backtest_completo_e_gbm_supera_media_movel(dados):
    prev = backtest.rodar(dados, verboso=False)
    assert len(prev) == config.N_RODADAS * len(modelos.MODELOS) * config.HORIZONTE * len(dados.series)
    r = backtest.resumo(prev).set_index("modelo")["WAPE"]
    assert r["Gradient boosting"] < r["Média móvel 4 sem"]
    assert backtest.melhor_modelo(prev) in modelos.MODELOS
