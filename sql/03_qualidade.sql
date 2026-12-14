-- Conferências de qualidade dos dados de entrada. Cada linha devolve um problema (ou nada).
-- 1) vendas negativas
SELECT 'unidades_negativas' AS checagem, COUNT(*) AS ocorrencias
FROM vendas_diarias WHERE unidades < 0
UNION ALL
-- 2) preço zerado ou negativo
SELECT 'preco_invalido', COUNT(*) FROM vendas_diarias WHERE preco <= 0
UNION ALL
-- 3) linhas duplicadas para o mesmo dia, loja e SKU
SELECT 'linhas_duplicadas', COUNT(*) FROM (
    SELECT data, loja, sku FROM vendas_diarias GROUP BY data, loja, sku HAVING COUNT(*) > 1
)
UNION ALL
-- 4) séries com número de dias diferente do esperado (buracos no calendário)
SELECT 'series_com_dias_faltando', COUNT(*) FROM (
    SELECT loja, sku, COUNT(*) AS dias FROM vendas_diarias GROUP BY loja, sku
    HAVING dias <> (SELECT COUNT(DISTINCT data) FROM vendas_diarias)
);
