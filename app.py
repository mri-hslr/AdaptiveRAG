
import os
from dotenv import load_dotenv
from groq import Groq
from data.documents import get_documents

# Load environment variables from .env
load_dotenv()
documents = get_documents()
# Get API key
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")

# Initialize Groq client
client = Groq(api_key=api_key)

# Send a test request
response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "user",
            "content": "Explain RAG in two sentences."
        }
    ],
    temperature=0.3
)

print(response.choices[0].message.content)

print("Documents loaded:", len(documents))
