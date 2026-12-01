"""Check that the Open LLM API key in .env works: lists models and sends a short prompt."""
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENLLM_API_KEY")
if not api_key:
    sys.exit("[FAIL] OPENLLM_API_KEY is not set. Copy .env.example to .env and add your key.")

try:
    client = OpenAI(api_key=api_key,
                    base_url=os.getenv("OPENLLM_BASE_URL", "https://openllm.scilifelab.se/api"))
    models = [m.id for m in client.models.list().data]
    model = os.getenv("OPENLLM_MODEL") or models[0]
    reply = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Reply with the single word: OK"}],
        max_tokens=5,
    )
except Exception as e:
    sys.exit(f"[FAIL] {type(e).__name__}: {e}")

print(f"[OK] {len(models)} models available: {', '.join(models)}")
print(f"[OK] {model} replied {reply.choices[0].message.content.strip()!r}")
