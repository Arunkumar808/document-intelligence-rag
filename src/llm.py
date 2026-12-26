
import os
import time
from dotenv import load_dotenv
from openai import (
    OpenAI,
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    APIStatusError
)

# Load environment variables
load_dotenv()

# Configuration
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

# Initialize Gemini client
client = OpenAI(
    api_key=API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    timeout=60,
    max_retries=0
)


def generate_response(
    prompt: str,
    system_prompt: str = "You are a helpful AI assistant.",
    temperature: float = 0.2,
    max_tokens: int = 2048,
    retries: int = 3
) -> dict:

    """
    Generate a response using Gemini.

    Returns:
        {
            "answer": str,
            "model": str,
            "usage": dict
        }
    """

    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    if not 0 <= temperature <= 2:
        raise ValueError("Temperature must be between 0 and 2.")

    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than zero.")

    for attempt in range(retries + 1):

        try:

            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=temperature,
                max_tokens=max_tokens
            )

            answer = response.choices[0].message.content

            if not answer or not answer.strip():
                raise RuntimeError("Gemini returned an empty response.")

            usage = {}

            if response.usage:
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }

            return {
                "answer": answer.strip(),
                "model": MODEL_NAME,
                "usage": usage
            }

        except (RateLimitError, APIConnectionError, APITimeoutError) as e:

            if attempt == retries:
                raise RuntimeError(
                    f"Gemini request failed after {retries + 1} attempts: {e}"
                ) from e

            wait_time = min(2 ** attempt, 10)

            print(
                f"Request failed. Retrying in {wait_time} seconds..."
            )

            time.sleep(wait_time)

        except APIStatusError as e:

            # Retry temporary server errors
            if e.status_code >= 500 and attempt < retries:
                time.sleep(min(2 ** attempt, 10))
                continue

            raise RuntimeError(
                f"Gemini API error ({e.status_code}): {e}"
            ) from e

        except Exception as e:

            raise RuntimeError(
                f"Unexpected LLM error: {e}"
            ) from e


# Independent testing
if __name__ == "__main__":

    try:

        result = generate_response(
            prompt="Explain RAG in simple words.",
            system_prompt="You are an expert GenAI tutor."
        )

        print("\nResponse:")
        print(result["answer"])

        print("\nModel:", result["model"])
        print("Token Usage:", result["usage"])

    except Exception as e:

        print("Error:", e)
