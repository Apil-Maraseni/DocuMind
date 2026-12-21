
import os
import time
import re

from dotenv import load_dotenv
from google import genai
from google.genai import errors


load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=api_key)


def expand_query(query, retries=3):
    """
    Generate alternative search queries while preserving
    the original question's technical meaning.
    """

    prompt = f"""
You are a search query reformulation system.

Generate exactly 3 alternative search queries for the
original question.

STRICT REQUIREMENTS:
1. Preserve the original meaning and intent.
2. Keep all important technical terms unchanged.
3. Use synonyms and alternative sentence structures.
4. Do not introduce additional topics or assumptions.
5. Do not answer the question.
6. Do not broaden or narrow the question's scope.
7. Return exactly 3 queries, one per line.
8. Do not number the queries or add explanations.

IMPORTANT TERMINOLOGY:
- "Landslide susceptibility" must remain "landslide susceptibility".
- Never replace it with vulnerability, hazard, risk,
  or terrain stability.

Original question:
{query}
"""

    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt
            )

            if not response.text:
                raise ValueError("Empty query expansion response.")

            lines = [
                line.strip()
                for line in response.text.splitlines()
                if line.strip()
            ]

            expanded_queries = []

            for line in lines:
                # Remove accidental numbering or bullet formatting.
                cleaned = re.sub(
                    r"^\s*(?:\d+[\.\)]\s*|[-*]\s*)",
                    "",
                    line
                ).strip()

                if not cleaned:
                    continue

                # Avoid duplicates, including the original query.
                if cleaned.casefold() == query.casefold():
                    continue

                if cleaned.casefold() not in {
                    q.casefold() for q in expanded_queries
                }:
                    expanded_queries.append(cleaned)

            # Accept only a complete set of three alternatives.
            if len(expanded_queries) != 3:
                raise ValueError(
                    f"Expected 3 unique alternatives, "
                    f"received {len(expanded_queries)}."
                )

            # Keep original query as the first retrieval query.
            return [query] + expanded_queries

        except errors.ServerError as e:
            if attempt == retries - 1:
                print(f"Query expansion unavailable: {e}")
                break

            time.sleep(2 ** attempt)

        except Exception as e:
            print(f"Query expansion failed: {e}")
            break

    # Safe fallback: original query only.
    return [query]
