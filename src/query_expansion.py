
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=api_key)



import time
from google.genai import errors


def expand_query(query, retries=3):

    prompt = f"""
    Generate exactly 3 alternative search queries for the original question.

    Strict requirements:
    - Preserve the exact meaning and intent of the original question.
    - Keep the central subject and technical concepts unchanged.
    - Use synonyms and alternative sentence structures only.
    - Do not replace technical terms with related but different concepts.
    - Do not introduce new topics or assumptions.
    - Do not answer the question.
    - Return exactly 3 queries, one per line.
    - Do not number the queries.

    Important:
    "Landslide susceptibility" must remain "landslide susceptibility".
    Never replace it with vulnerability, hazard, risk, or terrain stability.

    Original question: {query}
    """

    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt
            )

            expanded_queries = [
                line.strip()
                for line in response.text.splitlines()
                if line.strip()
            ]

            return [query] + expanded_queries[:3]

        except errors.ServerError:
            if attempt == retries - 1:
                print("Gemini unavailable. Using original query.")
                return [query]

            time.sleep(2 ** attempt)
