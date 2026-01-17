import os
import json
from typing import Dict
from dotenv import load_dotenv
from google import genai

# 1. Load variables from .env
load_dotenv()

# 2. Get and validate the API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found. Please ensure you have a .env file "
        "with 'GEMINI_API_KEY=your_key_here' in the root directory."
    )
else:
    print("✅ API Key loaded successfully!")

# 3. Initialize the Gemini Client
client = genai.Client(api_key=api_key)

# -------------------------------
# Function to summarize JSON
# -------------------------------
def summarize_json(data: Dict) -> str:
    """
    Send JSON data to Gemini and receive a text summary.
    """
    # Convert Dict to a formatted string
    json_str = json.dumps(data, indent=2)

    # prompt = (
    #     "You are an AI assistant analyzing vision model output. "
    #     "Summarize the following JSON data into a clear, natural language description "
    #     "for a human user. Focus on objects, the scene environment, and crowd density.\n\n"
    #     f"Data:\n{json_str}"
    # )

    prompt = (
        "You are an AI assistant analyzing vision model output. "
        "Summarize the following JSON data into a clear, natural language description "
        "for a human user. Focus on objects, the scene environment, and crowd density. "
        "Output instructions: Provide the response as a single continuous paragraph. "
        "Do not use bolding, double newlines, slashes, or special formatting symbols. "
        "Use only plain text sentences.\n"
        f"Data:\n{json_str}"
    )

    try:
        # Using Gemini 2.5 Flash-Lite for speed and free-tier efficiency
        response = client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=prompt
        )
        return response.text
    except Exception as e:
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )
            return response.text
        except Exception as exception:
            return f"Error generating summary: {str(exception)}"
