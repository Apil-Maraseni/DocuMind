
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
- Answer using only information explicitly stated in the excerpts.
- Preserve the document's own classifications of factors.
- Do not invent categories or assign factors to categories unless the document does so.
- Avoid repeating the same factor under multiple categories.
- Cite the exact page supporting each claim.
- Do not cite a page merely because it mentions the topic generally.
- If the excerpts do not support a detail, leave it out.
- Prefer the source that explicitly introduces or lists a factor.
- Use the classification table when describing factor categories.
- Do not cite every source that mentions a factor.
- Use one or two relevant page citations per bullet, not a list of every possible citation.
- Distinguish between factors used as model inputs and factors identified as most influential.
- Do not list geological or historical parameters as specific model inputs unless their actual variables are identified in the excerpts.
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
