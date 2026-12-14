-- Agrega as vendas diárias em semanas (segunda a domingo), por loja e SKU.
-- date(data, '-6 days', 'weekday 1') devolve a segunda-feira da semana de qualquer data.
SELECT
    date(data, '-6 days', 'weekday 1') AS semana,
    loja,
    sku,
    categoria,
    SUM(unidades)                      AS unidades,
    ROUND(AVG(preco), 2)               AS preco,
    MAX(promo)                         AS promo
FROM vendas_diarias
GROUP BY semana, loja, sku, categoria
ORDER BY loja, sku, semana;
