# Previsão de Demanda e Planejamento de Estoque

Projeto em Python e SQL que **prevê a demanda semanal** de produtos de varejo alimentício e mostra o **impacto da previsão no estoque**: quanto estoque é preciso para atender os clientes com cada modelo.

> **Sobre os dados:** são **sintéticos** (gerados por `previsao/dados.py`), com tendência, sazonalidade (Páscoa, verão, inverno), promoções e ruído. Como a "verdade" é conhecida, dá para conferir se o pipeline funciona. O código aceita dados reais: basta um CSV com as colunas `data, loja, sku, categoria, unidades, preco, promo`.
>
> **Sobre o uso de IA:** o projeto foi construído com apoio do Claude. Cada parte foi estudada e testada por mim, e as decisões estão explicadas abaixo.

![Erro por modelo](docs/wape_por_modelo.png)

## O problema

Prever pouco gera falta de produto e venda perdida. Prever muito gera estoque parado. O planejamento de demanda precisa de uma previsão boa **e** de uma forma de transformá-la em decisão de estoque.

## O que o projeto faz

1. **Dados e SQL:** carrega as vendas diárias (65,5 mil linhas, 15 SKUs em 3 lojas) num banco SQLite, confere a qualidade (`sql/03_qualidade.sql`), agrega por semana (`sql/01_semanal.sql`) e calcula a curva ABC com window functions (`sql/02_curva_abc.sql`).
2. **Previsão de 8 semanas à frente** com quatro modelos:
   - média móvel de 4 semanas (baseline);
   - sazonal ingênuo: repete a mesma semana do ano anterior (baseline);
   - Holt-Winters (suavização exponencial com sazonalidade anual), uma série por vez;
   - gradient boosting (scikit-learn), um modelo para todas as séries, com atrasos das vendas, médias móveis, promoção, preço e calendário.
3. **Teste com janela deslizante:** 4 rodadas de 8 semanas (32 semanas). Em cada rodada o modelo só enxerga o passado, como no dia a dia do planejamento.
4. **Estoque de segurança e simulação:** a partir do erro de cada previsão, calcula o estoque-alvo e simula a reposição semana a semana (lead time de 2 semanas), medindo estoque médio e taxa de atendimento.
5. **Dashboard** em HTML e **resumo semanal escrito por IA**, conferido por código.

## Resultados (dados sintéticos, 32 semanas de teste)

| Modelo | WAPE | Viés |
|---|---|---|
| **Gradient boosting** | **12,4%** | -2,1% |
| Holt-Winters | 15,1% | -0,7% |
| Sazonal ingênuo | 17,7% | -2,1% |
| Média móvel 4 sem | 19,4% | +0,6% |

- O gradient boosting ficou melhor em todas as categorias e classes ABC.
- Para atingir a mesma taxa de atendimento que a média móvel alcança no nível de serviço de 95% (97,3%), o gradient boosting precisou de **cerca de 32% menos estoque médio** (3.138 contra 4.640 unidades).

![Estoque x atendimento](docs/estoque_vs_atendimento.png)

![Exemplo de série](docs/serie_exemplo.png)

Dashboard interativo pronto em `docs/dashboard.html` (abra no navegador). Ele é gerado de novo a cada execução em `output/dashboard.html`.

## Como rodar

Pré-requisito: Python 3.10 ou mais novo.

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Mac/Linux:    source .venv/bin/activate
pip install -r requirements.txt

python -m previsao          # gera os dados, roda tudo e grava em output/
pytest                      # 27 testes
```

Depois abra `output/dashboard.html` no navegador. Para o resumo semanal escrito pela IA (opcional):

```bash
pip install -r requirements-ia.txt
# defina a variável de ambiente ANTHROPIC_API_KEY com a sua chave
python -m previsao
```

Sem a chave, o resumo é montado por regras e o dashboard avisa isso.

## Decisões de projeto

- **WAPE em vez de MAPE:** o MAPE divide pela venda real e quebra quando ela é zero. O WAPE soma os erros e divide pelo total vendido.
- **Sem vazamento de futuro:** todos os atrasos usados pelo modelo de machine learning são de 8 semanas ou mais (o horizonte), então ele nunca usa o que não saberia na data da previsão. Há testes que trocam as vendas futuras por valores absurdos e conferem que a previsão não muda.
- **Escolha do modelo só na rodada 1:** as rodadas 2 a 4 ficam limpas para a simulação de estoque.
- **Desvio do erro (sigma) só do passado:** o estoque de segurança de cada rodada usa o erro medido nas rodadas anteriores.
- **IA com conferência:** o código calcula todos os números; a IA só redige o texto. Se o texto trouxer um número que não está nos dados, ele é descartado e usa-se o texto por regras. Se a API falhar, o pipeline continua.

## Limitações

- Dados sintéticos: o resultado mostra que o método funciona, mas **não** diz quanto ele melhoraria um negócio real.
- A política de reposição é simplificada (um lead time fixo, venda perdida em vez de pedido pendente, previsão da semana usada como estimativa para o lead time).
- No mesmo nível de serviço alvo, o gradient boosting teve um pouco mais de semanas com falta (15% contra 12%), embora com bem menos estoque: o desvio do erro estimado no passado não captura tudo.
- Não há intervalos de previsão, nem tratamento de produtos novos ou de falta de estoque nos dados (venda censurada).
- A integração com a API da Anthropic foi testada com um cliente de mentira (`tests/test_inventario_e_ia.py`). Com a chave real, vale conferir alguns resumos.
- Não está pronto para produção: faltam orquestração, carga incremental e monitoramento.

## Próximos passos

Intervalos de previsão, hierarquia (previsão por categoria que fecha com a por SKU), dados reais (por exemplo, uma base pública do Kaggle) e carga incremental.

## Estrutura

```
previsao/      código (dados, banco, atributos, modelos, backtest, inventario, ia_resumo, relatorio)
sql/           consultas: agregação semanal, curva ABC, qualidade dos dados
tests/         27 testes automáticos (pytest)
docs/          dashboard de exemplo e imagens
```
