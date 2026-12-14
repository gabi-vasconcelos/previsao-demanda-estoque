"""Resumo semanal em linguagem simples, escrito por IA (Claude) e CONFERIDO por código.

Divisão de papéis:
  - o código calcula todos os números (previsão, erro, desvio);
  - a IA só transforma esses números em texto para quem planeja;
  - o código confere o texto: qualquer número que não esteja nos dados faz o resumo ser
    descartado e trocado por um texto montado por regras. A IA nunca "decide" nada.

Sem ANTHROPIC_API_KEY (ou sem o pacote `anthropic`), o resumo por regras é usado direto.
"""
from __future__ import annotations

import json
import os
import re

import pandas as pd

from . import config

MODELO_IA = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")

SISTEMA = (
    "Você escreve resumos curtos para uma equipe de planejamento de demanda. "
    "Use apenas os números que aparecem em <dados>; não calcule, arredonde nem invente nenhum outro. "
    "Não afirme causas: se citar uma possível explicação, diga que é uma hipótese a investigar. "
    "Escreva em português, em no máximo 4 frases, sem listas e sem títulos."
)


def fmt_int(x: float) -> str:
    return f"{round(x):d}"


def fmt_pct(x: float) -> str:
    return f"{abs(x) * 100:.1f}".replace(".", ",") + "%"


def montar_fatos(prev: pd.DataFrame, modelo: str, n_series: int = 3) -> dict:
    """Pega a última rodada do teste e destaca as séries com maior erro em unidades."""
    ultima = prev[(prev["modelo"] == modelo) & (prev["rodada"] == prev["rodada"].max())]
    g = ultima.groupby("serie").agg(real=("real", "sum"), previsto=("previsto", "sum")).reset_index()
    g["erro_abs"] = (g["previsto"] - g["real"]).abs()
    g = g.sort_values("erro_abs", ascending=False).head(n_series)
    itens = []
    for _, r in g.iterrows():
        desvio = (r["previsto"] - r["real"]) / r["real"] if r["real"] else 0.0
        itens.append({
            "serie": r["serie"],
            "vendeu_unidades": fmt_int(r["real"]),
            "previsto_unidades": fmt_int(r["previsto"]),
            "desvio": fmt_pct(desvio),
            "direcao": "previsto acima do real" if desvio > 0 else "previsto abaixo do real",
        })
    return {"modelo": modelo, "horizonte_semanas": str(config.HORIZONTE), "series": itens}


def _numeros(texto: str) -> set[str]:
    return {n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", texto)}


def numeros_permitidos(fatos: dict) -> set[str]:
    permitidos = _numeros(json.dumps({k: v for k, v in fatos.items() if k != "modelo"}, ensure_ascii=False))
    # números dentro do nome da série ("Loja Centro | CAF-01") não são dados de venda, mas podem ser citados
    return permitidos


def texto_por_regras(fatos: dict) -> str:
    partes = [f"Nas últimas {fatos['horizonte_semanas']} semanas do teste, as séries com maior erro de previsão "
              f"({fatos['modelo']}) foram:"]
    for s in fatos["series"]:
        partes.append(f"{s['serie']} (vendeu {s['vendeu_unidades']} unidades, previsto {s['previsto_unidades']}, "
                      f"{s['desvio']} {'acima' if 'acima' in s['direcao'] else 'abaixo'} do real);")
    return " ".join(partes).rstrip(";") + ". Vale investigar promoções, rupturas ou mudanças de preço nessas séries."


def validar(texto: str, fatos: dict) -> tuple[bool, set[str]]:
    """Confere se todos os números do texto vieram dos dados. Devolve (ok, números_suspeitos)."""
    suspeitos = _numeros(texto) - numeros_permitidos(fatos)
    return (len(suspeitos) == 0 and len(texto.strip()) > 0), suspeitos


def _cliente_padrao():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
    except ImportError:
        return None
    return anthropic.Anthropic()


def gerar_resumo(fatos: dict, cliente=None) -> tuple[str, str]:
    """Devolve (texto, origem), com origem 'ia' ou 'regras'."""
    cliente = cliente if cliente is not None else _cliente_padrao()
    if cliente is None:
        return texto_por_regras(fatos), "regras"
    try:
        resposta = cliente.messages.create(
            model=MODELO_IA, max_tokens=400, system=SISTEMA,
            messages=[{"role": "user", "content":
                       "<dados>\n" + json.dumps(fatos, ensure_ascii=False, indent=1) + "\n</dados>\n"
                       "Resuma onde a previsão mais errou."}])
        texto = resposta.content[0].text.strip()
    except Exception:
        return texto_por_regras(fatos), "regras"
    ok, _ = validar(texto, fatos)
    if not ok:
        return texto_por_regras(fatos), "regras"
    return texto, "ia"
