"""Executa o projeto inteiro:  python -m previsao  [--docs] [--csv caminho]"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import pandas as pd

from . import backtest, banco, config, dados as gerador, ia_resumo, inventario, relatorio


def main() -> None:
    ap = argparse.ArgumentParser(description="Previsão de demanda e planejamento de estoque")
    ap.add_argument("--csv", type=Path, default=None, help="CSV de vendas diárias (padrão: data/vendas_diarias.csv)")
    ap.add_argument("--docs", action="store_true", help="copia dashboard e imagens para a pasta docs/")
    args = ap.parse_args()
    inicio = time.time()

    csv = args.csv or (config.DADOS / "vendas_diarias.csv")
    if not csv.exists():
        print("1/6 Gerando dados sintéticos...")
        gerador.gravar(gerador.gerar(), csv)
    else:
        print(f"1/6 Usando {csv}")

    print("2/6 Carregando no SQLite e conferindo a qualidade dos dados...")
    con = banco.conectar(csv)
    q = banco.qualidade(con)
    print(q.to_string(index=False))
    if q["ocorrencias"].sum() > 0:
        raise SystemExit("Há problemas nos dados (veja acima). Corrija o CSV antes de continuar.")
    semanal = banco.semanal(con)
    dados = backtest.preparar(semanal)

    print(f"3/6 Teste com janela deslizante ({config.N_RODADAS} rodadas de {config.HORIZONTE} semanas)...")
    prev = backtest.rodar(dados)
    resumo = backtest.resumo(prev).sort_values("WAPE")
    melhor = backtest.melhor_modelo(prev)
    print(resumo.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"Modelo escolhido pela rodada 1: {melhor}")

    print("4/6 Simulando estoque de segurança e reposição...")
    sim = inventario.comparar(prev)
    corte = str(dados.semanas[backtest.origens(len(dados.semanas))[0] + 1].date())
    abc = banco.curva_abc(con, corte)

    print("5/6 Gerando o resumo semanal...")
    fatos = ia_resumo.montar_fatos(prev, melhor)
    texto, origem = ia_resumo.gerar_resumo(fatos)
    print(f"({origem}) {texto}")

    print("6/6 Gravando resultados em output/ ...")
    config.SAIDA.mkdir(exist_ok=True)
    prev.to_csv(config.SAIDA / "previsoes.csv", index=False)
    resumo.to_csv(config.SAIDA / "erro_por_modelo.csv", index=False)
    sim.to_csv(config.SAIDA / "simulacao_estoque.csv", index=False)
    abc.to_csv(config.SAIDA / "curva_abc.csv", index=False)
    (config.SAIDA / "resumo_semanal.txt").write_text(texto + "\n", encoding="utf-8")
    painel = relatorio.dashboard(dados, prev, sim, abc, melhor, texto, origem, config.SAIDA / "dashboard.html")
    imgs = relatorio.imagens(dados, prev, sim, melhor, config.SAIDA / "img")
    cmp_ = relatorio.estoque_para_mesmo_atendimento(sim, melhor, "Média móvel 4 sem")
    print(f"\n{melhor}: para a mesma taxa de atendimento da média móvel ({cmp_['taxa_atendimento']:.1%}), "
          f"estoque médio {cmp_['estoque_modelo']:.0f} contra {cmp_['estoque_referencia']:.0f} unidades "
          f"({cmp_['reducao']:.0%} menos).")
    if args.docs:
        (config.RAIZ / "docs").mkdir(exist_ok=True)
        shutil.copy(painel, config.RAIZ / "docs" / "dashboard.html")
        for i in imgs:
            shutil.copy(i, config.RAIZ / "docs" / i.name)
    print(f"\nPronto em {time.time() - inicio:.0f}s. Abra: {painel}")


if __name__ == "__main__":
    main()
