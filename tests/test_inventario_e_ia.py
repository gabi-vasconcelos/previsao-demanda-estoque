import json

import numpy as np
import pandas as pd

from previsao import ia_resumo, inventario


def test_previsao_perfeita_e_demanda_constante_atende_tudo():
    r = np.full(30, 10.0)
    res = inventario.simular_serie(r, r, np.zeros(30), z=1.645, lead_time=2)
    assert res["perdido"] == 0 and res["semanas_ruptura"] == 0


def test_previsao_baixa_sem_estoque_de_seguranca_gera_falta():
    r = np.full(30, 10.0)
    res = inventario.simular_serie(r, r * 0.5, np.zeros(30), z=1.645, lead_time=2)
    assert res["perdido"] > 0


def test_mais_estoque_de_seguranca_reduz_falta_e_aumenta_estoque():
    rng = np.random.default_rng(0)
    real = rng.poisson(50, 80).astype(float)
    prev = np.full(80, 50.0)
    baixo = inventario.simular_serie(real, prev, np.full(80, 7.0), z=0.0)
    alto = inventario.simular_serie(real, prev, np.full(80, 7.0), z=2.33)
    assert alto["perdido"] <= baixo["perdido"]
    assert alto["estoque_medio"] > baixo["estoque_medio"]


def test_z_do_servico():
    assert abs(inventario.z_do_servico(0.95) - 1.645) < 0.001
    assert inventario.z_do_servico(0.5) == 0


def test_sigma_usa_so_rodadas_anteriores():
    prev = pd.DataFrame({"modelo": "m", "serie": ["a"] * 3, "rodada": [1, 2, 3],
                         "real": [10.0, 10.0, 10.0], "previsto": [12.0, 10.0, 0.0]})
    s = inventario.sigma_por_rodada(prev, "m").set_index("rodada")["sigma"]
    assert 1 not in s.index                            # rodada 1 não tem passado
    assert s[2] == 2.0                                 # só viu o erro da rodada 1
    assert np.isclose(s[3], np.sqrt((4 + 0) / 2))      # a rodada 3 nunca entra no próprio sigma


FATOS = {"modelo": "M", "horizonte_semanas": "8", "series": [
    {"serie": "Loja X | ABC-01", "vendeu_unidades": "872", "previsto_unidades": "1085",
     "desvio": "24,4%", "direcao": "previsto acima do real"}]}


class _Resposta:
    def __init__(self, texto):
        self.content = [type("B", (), {"text": texto})()]


class ClienteFalso:
    """Imita o cliente da Anthropic sem chamar a API."""
    def __init__(self, texto=None, erro=None):
        self.texto, self.erro, self.chamadas = texto, erro, []
        self.messages = self

    def create(self, **kw):
        self.chamadas.append(kw)
        if self.erro:
            raise self.erro
        return _Resposta(self.texto)


def test_resumo_da_ia_com_numeros_corretos_e_aceito():
    texto = "Loja X | ABC-01 vendeu 872 unidades e a previsão foi 1085, 24,4% acima do real."
    cli = ClienteFalso(texto)
    out, origem = ia_resumo.gerar_resumo(FATOS, cliente=cli)
    assert origem == "ia" and out == texto
    assert "<dados>" in cli.chamadas[0]["messages"][0]["content"]


def test_resumo_da_ia_com_numero_inventado_e_descartado():
    cli = ClienteFalso("Loja X | ABC-01 vendeu 900 unidades, 24,4% acima do real.")
    out, origem = ia_resumo.gerar_resumo(FATOS, cliente=cli)
    assert origem == "regras" and "900" not in out


def test_falha_da_api_cai_para_regras():
    out, origem = ia_resumo.gerar_resumo(FATOS, cliente=ClienteFalso(erro=RuntimeError("fora do ar")))
    assert origem == "regras" and "872" in out


def test_sem_chave_usa_regras(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    out, origem = ia_resumo.gerar_resumo(FATOS)
    assert origem == "regras"


def test_fatos_vem_do_teste_e_tem_formato_esperado():
    linhas = []
    for rodada in (1, 2):
        for serie, real, prev in (("s1", 100, 150), ("s2", 100, 101)):
            linhas.append({"modelo": "M", "rodada": rodada, "serie": serie, "real": real, "previsto": prev})
    f = ia_resumo.montar_fatos(pd.DataFrame(linhas), "M", n_series=1)
    assert f["series"][0]["serie"] == "s1"
    assert f["series"][0]["desvio"] == "50,0%"
    json.dumps(f)                                      # serializável
