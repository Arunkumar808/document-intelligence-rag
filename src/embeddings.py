
import os
import time
import random
import requests

from dotenv import load_dotenv
from typing import Literal


# Load environment variables
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

MODEL_NAME = "gemini-embedding-001"
EMBEDDING_DIMENSION = 768

API_URL = (
    "https://generativelanguage.googleapis.com/"
    f"v1beta/models/{MODEL_NAME}:embedContent"
)

MAX_RETRIES = 5
REQUEST_TIMEOUT = 60


def generate_embedding(
    text: str,
    task_type: Literal[
        "RETRIEVAL_DOCUMENT",
        "RETRIEVAL_QUERY"
    ] = "RETRIEVAL_DOCUMENT"
) -> list[float]:

    """
    Generate embeddings using Gemini.

    Args:
        text: Text to convert into a vector.
        task_type:
            RETRIEVAL_DOCUMENT for PDF chunks.
            RETRIEVAL_QUERY for user questions.

    Returns:
        A list of 768 floating-point values.
    """

    # Validate API key
    if not API_KEY:
        raise ValueError(
            "GEMINI_API_KEY not found in .env file."
        )

    # Validate input
    if not isinstance(text, str):
        raise TypeError("Embedding input must be a string.")

    text = text.strip()

    if not text:
        raise ValueError("Cannot generate embedding for empty text.")

    if task_type not in [
        "RETRIEVAL_DOCUMENT",
        "RETRIEVAL_QUERY"
    ]:
        raise ValueError("Invalid embedding task type.")

    # Request headers
    headers = {
        "Content-Type": "application/json"
    }

    params = {
        "key": API_KEY
    }

    # Gemini embedding payload
    payload = {
        "model": f"models/{MODEL_NAME}",
        "content": {
            "parts": [
                {"text": text}
            ]
        },
        "taskType": task_type,
        "outputDimensionality": EMBEDDING_DIMENSION
    }

    # API request with retry handling
    for attempt in range(MAX_RETRIES + 1):

        try:

            response = requests.post(
                API_URL,
                headers=headers,
                params=params,
                json=payload,
                timeout=REQUEST_TIMEOUT
            )

            # Retry temporary API errors
            if response.status_code in [
                408, 429, 500, 502, 503, 504
            ]:

                if attempt == MAX_RETRIES:
                    response.raise_for_status()

                retry_after = response.headers.get("Retry-After")

                if retry_after:
                    try:
                        delay = min(float(retry_after), 60)
                    except ValueError:
                        delay = min(2 ** (attempt + 1), 60)
                else:
                    delay = min(2 ** (attempt + 1), 60)

                delay += random.uniform(0, 1)

                print(
                    f"Embedding API temporarily unavailable. "
                    f"Retrying in {delay:.1f} seconds..."
                )

                time.sleep(delay)
                continue

            # Raise non-retryable errors
            response.raise_for_status()

            data = response.json()

            # Extract vector
            vector = data.get(
                "embedding", {}
            ).get("values")

            if not vector:
                raise RuntimeError(
                    "Gemini returned an empty embedding."
                )

            # Validate vector dimension
            if len(vector) != EMBEDDING_DIMENSION:
                raise ValueError(
                    f"Expected {EMBEDDING_DIMENSION} dimensions, "
                    f"received {len(vector)}."
                )

            # Validate vector values
            if not all(
                isinstance(value, (int, float))
                and float("-inf") < float(value) < float("inf")
                for value in vector
            ):
                raise ValueError(
                    "Embedding contains invalid numerical values."
                )

            return [float(value) for value in vector]

        except requests.exceptions.Timeout as e:

            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    "Embedding API request timed out."
                ) from e

            delay = min(2 ** (attempt + 1), 60)

            print(
                f"Request timed out. Retrying in {delay} seconds..."
            )

            time.sleep(delay)

        except requests.exceptions.ConnectionError as e:

            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    "Unable to connect to Gemini API."
                ) from e

            delay = min(2 ** (attempt + 1), 60)

            print(
                f"Connection error. Retrying in {delay} seconds..."
            )

            time.sleep(delay)

        except requests.exceptions.HTTPError as e:

            raise RuntimeError(
                f"Gemini Embedding API error: "
                f"{response.status_code} - {response.text}"
            ) from e

    raise RuntimeError("Embedding generation failed.")


# Independent testing
if __name__ == "__main__":

    try:

        text = (
            "Financial reports explain economic performance."
        )

        vector = generate_embedding(
            text,
            task_type="RETRIEVAL_DOCUMENT"
        )

        print("\nEmbedding generated successfully!")

        print("Model:", MODEL_NAME)

        print("Embedding dimensions:", len(vector))

        print("First 10 values:", vector[:10])

    except Exception as e:

        print("Error:", e)
