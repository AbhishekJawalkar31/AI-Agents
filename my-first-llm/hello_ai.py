from dotenv import load_dotenv
from google import genai

load_dotenv()            # reads GEMINI_API_KEY from your .env file

client = genai.Client()  # finds the key automatically

response = client.models.generate_content(
    model="gemini-3.5-flash",
    contents="Pick a number between 1 to 100.",
)

print(response.text)