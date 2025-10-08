import os

from dotenv import load_dotenv
from openai import OpenAI

# Load NVIDIA API key from environment (supports .env files for local dev)
load_dotenv()
api_key = os.getenv("NVIDIA_API_KEY")
if not api_key:
    raise RuntimeError(
        "NVIDIA_API_KEY is not set. Add it to your environment or a local .env file."
    )

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=api_key,
)

completion = client.chat.completions.create(
    model="meta/llama3-70b-instruct",
    messages=[{"role": "user", "content": "hello"}],
    temperature=0.5,
    top_p=1,
    max_tokens=1024,
    stream=True,
)

for chunk in completion:
    if chunk.choices[0].delta.content is not None:
        print(chunk.choices[0].delta.content, end="")
