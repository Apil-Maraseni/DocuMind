
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=api_key)


def expand_query(query):

    prompt = f"""
    Generate 3 alternative search queries for the user's question.

    Requirements:
    - Preserve the original meaning.
    - Use different relevant terminology.
    - Do not answer the question.
    - Do not assume information not present in the question.
    - Return only the 3 queries, one per line.
    - Do not number them.

    Original question: {query}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    expanded_queries = [
        line.strip()
        for line in response.text.splitlines()
        if line.strip()
    ]

    return [query] + expanded_queries
