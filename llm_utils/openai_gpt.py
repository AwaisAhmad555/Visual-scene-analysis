import json
from typing import Dict
import openai
from dotenv import load_dotenv
import os

# -------------------------------
# Load .env and validate API key
# -------------------------------
load_dotenv()  # Load environment variables from .env

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError(
        "❌ OPENAI_API_KEY not found! Make sure you have a .env file in the project root with your key."
    )

openai.api_key = api_key
print("✅ OpenAI API key loaded successfully")


# -------------------------------
# Function to summarize JSON
# -------------------------------
def summarize_json(data: Dict) -> str:
    """
    Send JSON data to OpenAI GPT and receive a text summary.
    """
    json_str = json.dumps(data, indent=2)

    prompt = f"Please provide a concise summary of the following JSON data:\n\n{json_str}"

    try:
        # response = openai.ChatCompletion.create(
        response = openai.chat.completions.create(
            model="gpt-3.5-turbo",  # free tier supported
            messages=[
                {"role": "system", "content": "You are a helpful assistant that summarizes JSON data."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=300
        )
        summary = response.choices[0].message.content.strip()
        return summary

    except Exception as e:
        return f"Error generating summary: {e}"
