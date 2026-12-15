CYPHER 25
MATCH (node:Document)
    SEARCH node IN (
        FULLTEXT INDEX {index_name}
        FOR $search_query
        LIMIT $limit
    ) SCORE AS score

RETURN node, score
ORDER BY score DESC;