import os
from langfuse import Langfuse, propagate_attributes
from dotenv import load_dotenv

load_dotenv()


client = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST")
)

print(client)

# https://github.com/langfuse/langfuse.git (push)
# docker compose up -d
