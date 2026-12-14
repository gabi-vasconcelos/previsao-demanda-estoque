"""Dashboard HTML (Plotly) e imagens para o README (matplotlib)."""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import backtest, config

CORES = {"Média móvel 4 sem": "#9aa5b1", "Sazonal ingênuo": "#c9a227",
         "Holt-Winters": "#3b82c4", "Gradient boosting": "#1f7a4d"}


def estoque_para_mesmo_atendimento(sim: pd.DataFrame, modelo: str, referencia: str,
                                   nivel: float = config.NIVEL_SERVICO) -> dict:
    """Quanto estoque cada modelo precisa para atingir a taxa de atendimento que a referência
    alcança no nível de serviço `nivel` (interpolação entre os pontos simulados)."""
    ref = sim[(sim["modelo"] == referencia) & (sim["nivel_servico_alvo"] == nivel)].iloc[0]
    curva = sim[sim["modelo"] == modelo].sort_values("taxa_atendimento")
    estoque = float(np.interp(ref["taxa_atendimento"], curva["taxa_atendimento"], curva["estoque_medio_unid"]))
    return {"taxa_atendimento": float(ref["taxa_atendimento"]),
            "estoque_referencia": float(ref["estoque_medio_unid"]),
            "estoque_modelo": estoque,
            "reducao": 1 - estoque / float(ref["estoque_medio_unid"])}


def wape_por_classe(prev: pd.DataFrame, abc: pd.DataFrame, dados) -> pd.DataFrame:
    p = prev.copy()
    p["sku"] = p["serie"].str.split(" \\| ").str[1]
    p = p.merge(abc[["sku", "classe"]], on="sku", how="left")
    return backtest.resumo(p, ("classe", "modelo"))


def _pct(x: float, casas: int = 1) -> str:
    return f"{x * 100:.{casas}f}%".replace(".", ",")


def dashboard(dados, prev, sim, abc, melhor, texto_ia, origem_texto, caminho: Path) -> Path:
    resumo = backtest.resumo(prev)
    wape_melhor = float(resumo.loc[resumo["modelo"] == melhor, "WAPE"].iloc[0])
    wape_base = float(resumo.loc[resumo["modelo"] == "Média móvel 4 sem", "WAPE"].iloc[0])
    cmp_estoque = estoque_para_mesmo_atendimento(sim, melhor, "Média móvel 4 sem")
    ordem = list(CORES)

    fig = make_subplots(
        rows=3, cols=2, vertical_spacing=0.14, horizontal_spacing=0.09,
        specs=[[{}, {}], [{"colspan": 2}, None], [{}, {}]],
        subplot_titles=("Erro de previsão por modelo (WAPE, menor é melhor)",
                        "Erro por categoria (WAPE)",
                        "Vendas reais x previsão - escolha a série no menu",
                        "Estoque médio x taxa de atendimento (cada ponto = um nível de serviço)",
                        "Erro por classe ABC (WAPE)"))
    # 1) WAPE por modelo
    r = resumo.set_index("modelo").loc[ordem].reset_index()
    fig.add_trace(go.Bar(x=r["modelo"], y=r["WAPE"], marker_color=[CORES[m] for m in r["modelo"]],
                         text=[_pct(v) for v in r["WAPE"]], textposition="outside", showlegend=False), 1, 1)
    # 2) WAPE por categoria
    pc = backtest.resumo(prev, ("categoria", "modelo"))
    for m in ordem:
        d = pc[pc["modelo"] == m]
        fig.add_trace(go.Bar(name=m, x=d["categoria"], y=d["WAPE"], marker_color=CORES[m],
                             legendgroup=m), 1, 2)
    # 3) série real x previsão (dropdown)
    n_fixos = len(fig.data)
    series = dados.series
    base_prev = prev[prev["modelo"].isin([melhor, "Média móvel 4 sem"])]
    for j, s in enumerate(series):
        hist = pd.Series(dados.y[:, j], index=dados.semanas)
        visivel = j == 0
        fig.add_trace(go.Scatter(x=hist.index[-80:], y=hist.values[-80:], name="Vendas reais",
                                 mode="lines", line=dict(color="#222", width=2), visible=visivel,
                                 showlegend=visivel, legendgroup="real"), 2, 1)
        for m, estilo in ((melhor, dict(color=CORES[melhor], width=2.5)),
                          ("Média móvel 4 sem", dict(color=CORES["Média móvel 4 sem"], dash="dot", width=2))):
            d = base_prev[(base_prev["serie"] == s) & (base_prev["modelo"] == m)].sort_values("semana")
            fig.add_trace(go.Scatter(x=d["semana"], y=d["previsto"], mode="lines+markers", name=f"Previsão: {m}",
                                     line=estilo, visible=visivel, showlegend=visivel, legendgroup=m), 2, 1)
    botoes = []
    for j, s in enumerate(series):
        vis = [True] * n_fixos + [False] * (3 * len(series))
        for k in range(3):
            vis[n_fixos + 3 * j + k] = True
        botoes.append(dict(label=s, method="update", args=[{"visible": vis}]))
    # 4) estoque x atendimento
    for m in ordem:
        d = sim[sim["modelo"] == m].sort_values("nivel_servico_alvo")
        fig.add_trace(go.Scatter(x=d["estoque_medio_unid"], y=d["taxa_atendimento"], mode="lines+markers",
                                 name=m, line=dict(color=CORES[m]), legendgroup=m, showlegend=False,
                                 text=[f"nível de serviço alvo {_pct(v, 0)}" for v in d["nivel_servico_alvo"]],
                                 hovertemplate="estoque médio %{x:,.0f} un<br>atendimento %{y:.1%}<br>%{text}"), 3, 1)
    # 5) WAPE por classe ABC
    pcl = wape_por_classe(prev, abc, dados)
    for m in ordem:
        d = pcl[pcl["modelo"] == m].sort_values("classe")
        fig.add_trace(go.Bar(x=d["classe"], y=d["WAPE"], name=m, marker_color=CORES[m],
                             legendgroup=m, showlegend=False), 3, 2)

    fig.update_yaxes(tickformat=".0%", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", row=1, col=2)
    fig.update_yaxes(title_text="unidades por semana", row=2, col=1)
    fig.update_xaxes(title_text="estoque médio total (unidades)", row=3, col=1)
    fig.update_yaxes(title_text="taxa de atendimento", tickformat=".1%", row=3, col=1)
    fig.update_yaxes(tickformat=".0%", row=3, col=2)
    fig.update_layout(
        height=1320, template="plotly_white", barmode="group", margin=dict(t=90, l=70, r=30, b=50),
        legend=dict(orientation="h", y=1.07, x=0), font=dict(family="Arial, sans-serif", size=13),
        updatemenus=[dict(type="dropdown", x=0.0, y=0.585, xanchor="left", yanchor="bottom", buttons=botoes)])

    kpis = [
        (_pct(wape_melhor), f"WAPE do {melhor}", f"vs {_pct(wape_base)} da média móvel de 4 semanas"),
        (_pct(cmp_estoque["reducao"], 0), "menos estoque médio",
         f"para o mesmo atendimento ({_pct(cmp_estoque['taxa_atendimento'])}) que a média móvel dá no nível de serviço de {_pct(config.NIVEL_SERVICO, 0)}"),
        (f"{len(dados.series)}", "séries previstas",
         f"{len(set(dados.skus))} SKUs x {len(set(dados.lojas))} lojas, {config.N_RODADAS} rodadas de {config.HORIZONTE} semanas"),
    ]
    cards = "".join(f'<div class="kpi"><div class="v">{html.escape(v)}</div><div class="t">{html.escape(t)}</div>'
                    f'<div class="s">{html.escape(s)}</div></div>' for v, t, s in kpis)
    rotulo = "escrito por IA (Claude) e conferido por código" if origem_texto == "ia" else "montado por regras (sem chave da API de IA)"
    pagina = f"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<title>Previsão de demanda e planejamento de estoque</title>
<style>
body{{font-family:Arial,sans-serif;margin:0;background:#f6f7f9;color:#222}}
main{{max-width:1180px;margin:0 auto;padding:24px}}
h1{{font-size:24px;margin:0 0 4px}} .sub{{color:#555;margin-bottom:18px}}
.kpis{{display:flex;gap:14px;margin-bottom:18px;flex-wrap:wrap}}
.kpi{{background:#fff;border-radius:10px;padding:14px 18px;flex:1;min-width:230px;box-shadow:0 1px 3px #0001}}
.kpi .v{{font-size:30px;font-weight:bold;color:#1f7a4d}} .kpi .t{{font-weight:bold}} .kpi .s{{font-size:12px;color:#666;margin-top:4px}}
.box{{background:#fff;border-radius:10px;padding:14px 18px;margin:14px 0;box-shadow:0 1px 3px #0001}}
.box h3{{margin:0 0 6px;font-size:15px}} .tag{{font-size:12px;color:#666}}
.aviso{{font-size:12px;color:#666}}
</style></head><body><main>
<h1>Previsão de demanda e planejamento de estoque</h1>
<div class="sub">Dados sintéticos de varejo alimentício. Teste com janela deslizante: {config.N_RODADAS} rodadas, previsão de {config.HORIZONTE} semanas à frente.</div>
<div class="kpis">{cards}</div>
<div class="box"><h3>Resumo semanal para o planejamento <span class="tag">({rotulo})</span></h3>{html.escape(texto_ia)}</div>
<div class="box">{fig.to_html(include_plotlyjs=True, full_html=False)}</div>
<div class="aviso">A comparação de estoque usa as rodadas 2 a {config.N_RODADAS}. O modelo foi escolhido só pela rodada 1. Política de reposição simplificada, com lead time de {config.LEAD_TIME} semanas.</div>
</main></body></html>"""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(pagina, encoding="utf-8")
    return caminho


def imagens(dados, prev, sim, melhor, pasta: Path) -> list[Path]:
    """PNGs simples para o README."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pasta.mkdir(parents=True, exist_ok=True)
    saidas = []
    ordem = list(CORES)
    resumo = backtest.resumo(prev).set_index("modelo").loc[ordem]

    fig, ax = plt.subplots(figsize=(7, 3.8))
    barras = ax.bar(ordem, resumo["WAPE"] * 100, color=[CORES[m] for m in ordem])
    for b, v in zip(barras, resumo["WAPE"]):
        ax.text(b.get_x() + b.get_width() / 2, v * 100 + 0.3, f"{v * 100:.1f}%".replace(".", ","), ha="center")
    ax.set_ylabel("WAPE (%) - menor é melhor")
    ax.set_title("Erro de previsão por modelo (32 semanas de teste)")
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=12)
    fig.tight_layout()
    p = pasta / "wape_por_modelo.png"; fig.savefig(p, dpi=130); plt.close(fig); saidas.append(p)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m in ordem:
        d = sim[sim["modelo"] == m].sort_values("nivel_servico_alvo")
        ax.plot(d["estoque_medio_unid"], d["taxa_atendimento"] * 100, marker="o", label=m, color=CORES[m])
    ax.set_xlabel("estoque médio total (unidades)")
    ax.set_ylabel("taxa de atendimento (%)")
    ax.set_title("Mais atendimento com menos estoque: curva mais alta e à esquerda é melhor")
    ax.title.set_fontsize(10)
    ax.legend(); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p = pasta / "estoque_vs_atendimento.png"; fig.savefig(p, dpi=130); plt.close(fig); saidas.append(p)

    # série de exemplo: a de maior volume
    j = int(np.argmax(dados.y.sum(axis=0)))
    s = dados.series[j]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(dados.semanas[-80:], dados.y[-80:, j], color="#222", lw=2, label="Vendas reais")
    for m, ls in ((melhor, "-"), ("Média móvel 4 sem", ":")):
        d = prev[(prev["serie"] == s) & (prev["modelo"] == m)].sort_values("semana")
        ax.plot(d["semana"], d["previsto"], ls, marker="o", ms=3, color=CORES[m], label=f"Previsão: {m}")
    ax.set_title(f"{s}")
    ax.set_ylabel("unidades por semana"); ax.legend(); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p = pasta / "serie_exemplo.png"; fig.savefig(p, dpi=130); plt.close(fig); saidas.append(p)
    return saidas
