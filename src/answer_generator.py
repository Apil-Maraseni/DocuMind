
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=api_key)


def generate_answer(query, retrieved_chunks):

    context = ""

    for i, chunk in enumerate(retrieved_chunks, 1):
        pages = ", ".join(map(str, chunk["pages"]))

        context += f"""
Source {i}
Page(s): {pages}
Content:
{chunk["text"]}

"""

    prompt = f"""
You are DocuMind, an AI document question-answering assistant.

Answer the user's question using ONLY the provided document excerpts.

Requirements:
- Give a clear and accurate answer.
- Do not use outside knowledge or invent information.
- If the excerpts do not contain enough information, say so.
- Cite supporting information using page numbers in this format: [p. 25].
- Include citations throughout the answer where appropriate.
- Do not cite pages that do not support the statement.

Document excerpts:
{context}

User question:
{query}

Answer:
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text
