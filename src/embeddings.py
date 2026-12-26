
import os
import time
import random
import requests

from dotenv import load_dotenv
from typing import Literal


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

    """Generate a 768-dimensional Gemini embedding."""

    if not API_KEY:
        raise ValueError(
            "GEMINI_API_KEY environment variable is missing."
        )

    if not isinstance(text, str):
        raise TypeError("Embedding input must be a string.")

    text = text.strip()

    if not text:
        raise ValueError("Cannot embed empty text.")

    if task_type not in (
        "RETRIEVAL_DOCUMENT",
        "RETRIEVAL_QUERY"
    ):
        raise ValueError("Invalid embedding task type.")

    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": API_KEY
    }

    payload = {
        "model": f"models/{MODEL_NAME}",
        "content": {
            "parts": [{"text": text}]
        },
        "taskType": task_type,
        "outputDimensionality": EMBEDDING_DIMENSION
    }

    retryable_statuses = (408, 429, 500, 502, 503, 504)

    for attempt in range(MAX_RETRIES + 1):

        try:
            response = requests.post(
                API_URL,
                headers=headers,
                json=payload,
                timeout=REQUEST_TIMEOUT
            )

            if response.status_code in retryable_statuses:

                if attempt == MAX_RETRIES:
                    response.raise_for_status()

                retry_after = response.headers.get("Retry-After")

                try:
                    delay = min(float(retry_after), 60) if retry_after else min(
                        2 ** (attempt + 1), 60
                    )
                except ValueError:
                    delay = min(2 ** (attempt + 1), 60)

                delay += random.uniform(0, 1)

                print(
                    f"Gemini temporarily unavailable. "
                    f"Retrying in {delay:.1f} seconds."
                )

                time.sleep(delay)
                continue

            response.raise_for_status()

            data = response.json()
            vector = data.get("embedding", {}).get("values")

            if not vector:
                raise RuntimeError(
                    "Gemini returned an empty embedding."
                )

            if len(vector) != EMBEDDING_DIMENSION:
                raise ValueError(
                    f"Expected {EMBEDDING_DIMENSION} dimensions, "
                    f"received {len(vector)}."
                )

            if not all(
                isinstance(value, (int, float))
                and float("-inf") < float(value) < float("inf")
                for value in vector
            ):
                raise ValueError("Embedding contains invalid values.")

            return [float(value) for value in vector]

        except requests.exceptions.HTTPError as e:
            raise RuntimeError(
                f"Gemini API error: {response.status_code} - "
                f"{response.text}"
            ) from e

        except (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError
        ) as e:

            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    f"Gemini API connection failed: {e}"
                ) from e

            delay = min(2 ** (attempt + 1), 60)

            print(f"Connection problem. Retrying in {delay} seconds.")
            time.sleep(delay)

    raise RuntimeError("Embedding generation failed.")


if __name__ == "__main__":

    try:
        vector = generate_embedding(
            "Financial reports explain economic performance.",
            task_type="RETRIEVAL_DOCUMENT"
        )

        print("Embedding generated successfully.")
        print("Model:", MODEL_NAME)
        print("Dimensions:", len(vector))
        print("First 10 values:", vector[:10])

    except Exception as e:
        print("Error:", e)
