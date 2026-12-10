from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()

history = []  # the chatbot's memory: every message so far

print("Chatbot ready! Type 'quit' to exit.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() == "quit":
        break

    # 1. Add your message to the history
    history.append({"role": "user", "parts": [{"text": user_input}]})

    # 2. Send the WHOLE history to the model
    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=history,
        config=types.GenerateContentConfig(
            system_instruction="You are a friendly tutor who explains things simply.",
        ),
    )

    # 3. Add the model's reply to the history too
    reply = response.text
    history.append({"role": "model", "parts": [{"text": reply}]})

    print(f"AI: {reply}\n")