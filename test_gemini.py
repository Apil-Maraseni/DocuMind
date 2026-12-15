
from src.query_expansion import expand_query

query = "What factors were used for landslide susceptibility mapping?"

queries = expand_query(query)

for i, q in enumerate(queries, 1):
    print(f"{i}. {q}")
