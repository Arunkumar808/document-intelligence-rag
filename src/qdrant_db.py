
import os
from qdrant_client import QdrantClient

# Load Qdrant Cloud credentials
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

# Validate environment variables
if not QDRANT_URL:
    raise ValueError("QDRANT_URL environment variable is missing.")

if not QDRANT_API_KEY:
    raise ValueError("QDRANT_API_KEY environment variable is missing.")

# Create one shared Qdrant client
client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    timeout=60
)


def close_qdrant():
    """Close the Qdrant connection."""
    client.close()
