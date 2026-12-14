import numpy as np
import pandas as pd

from previsao import banco, dados as gerador


def test_geracao_e_deterministica():
    a, b = gerador.gerar(semente=1), gerador.gerar(semente=1)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(gerador.gerar(semente=2))


def test_dados_gerados_sao_validos():
    df = gerador.gerar()
    assert (df["unidades"] >= 0).all() and (df["preco"] > 0).all()
    assert df["promo"].isin([0, 1]).all()
    assert df["sku"].nunique() == 15 and df["loja"].nunique() == 3


def test_agregacao_semanal_nao_perde_nem_cria_vendas(con):
    diario = pd.read_sql_query("SELECT SUM(unidades) AS t FROM vendas_diarias", con)["t"][0]
    semanal = banco.semanal(con)["unidades"].sum()
    assert semanal == diario


def test_toda_serie_tem_208_semanas_seguidas(con):
    s = banco.semanal(con)
    assert (s.groupby(["loja", "sku"]).size() == 208).all()
    datas = s["semana"].drop_duplicates().sort_values()
    assert (datas.diff().dropna() == pd.Timedelta(days=7)).all()
    assert (datas.dt.dayofweek == 0).all()            # toda semana começa na segunda


def test_qualidade_limpa_nos_dados_gerados(con):
    assert banco.qualidade(con)["ocorrencias"].sum() == 0


def test_qualidade_detecta_problemas(csv_vendas, tmp_path):
    df = pd.read_csv(csv_vendas)
    df.loc[0, "unidades"] = -5                         # venda negativa
    df.loc[1, "preco"] = 0                             # preço inválido
    df = df.iloc[:-10]                                 # buracos no calendário da última série
    df = pd.concat([df, df.iloc[[2]]])                 # linha duplicada
    caminho = tmp_path / "sujo.csv"
    df.to_csv(caminho, index=False)
    q = banco.qualidade(banco.conectar(caminho)).set_index("checagem")["ocorrencias"]
    assert q["unidades_negativas"] == 1
    assert q["preco_invalido"] == 1
    assert q["linhas_duplicadas"] >= 1
    assert q["series_com_dias_faltando"] >= 1


def test_csv_sem_coluna_obrigatoria_da_erro(tmp_path):
    caminho = tmp_path / "ruim.csv"
    pd.DataFrame({"data": ["2024-01-01"], "loja": ["A"]}).to_csv(caminho, index=False)
    try:
        banco.conectar(caminho)
        assert False, "deveria falhar"
    except ValueError as e:
        assert "sem as colunas" in str(e)


def test_curva_abc_so_usa_periodo_anterior_ao_corte(con):
    abc = banco.curva_abc(con, "2024-01-01")
    assert set(abc["classe"]) <= {"A", "B", "C"}
    assert abc["classe"].iloc[0] == "A"                # o maior item é sempre A
    assert abc["receita"].is_monotonic_decreasing
    recente = banco.curva_abc(con, "2025-12-31")
    assert abc["receita"].sum() < recente["receita"].sum()
