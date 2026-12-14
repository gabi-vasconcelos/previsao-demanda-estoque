-- Curva ABC por SKU usando só o período de treino (antes da data de corte, parâmetro :corte).
-- A: itens que formam os primeiros 80% da receita; B: até 95%; C: o resto.
-- A conta usa o acumulado ANTES de somar o item, para que o item que cruza 80% ainda seja A.
WITH receita AS (
    SELECT sku, SUM(unidades * preco) AS receita
    FROM vendas_diarias
    WHERE data < :corte
    GROUP BY sku
),
acumulado AS (
    SELECT
        sku,
        receita,
        SUM(receita) OVER (ORDER BY receita DESC
                           ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS acum_anterior,
        SUM(receita) OVER ()                                                   AS total
    FROM receita
)
SELECT
    sku,
    ROUND(receita, 2) AS receita,
    CASE
        WHEN COALESCE(acum_anterior, 0) / total < 0.80 THEN 'A'
        WHEN COALESCE(acum_anterior, 0) / total < 0.95 THEN 'B'
        ELSE 'C'
    END AS classe
FROM acumulado
ORDER BY receita DESC;
