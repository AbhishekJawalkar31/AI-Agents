from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()
MODEL = "gemini-3.5-flash"


# 1. The real Python function (your tool)
def get_weather(city: str) -> dict:
    fake_data = {
        "pune": {"temp_c": 28, "condition": "Sunny"},
        "mumbai": {"temp_c": 31, "condition": "Humid"},
        "delhi": {"temp_c": 15, "condition": "Foggy"},
    }
    return fake_data.get(city.lower(), {"error": f"No data for {city}"})


# 2. Describe the tool to the model
weather_declaration = {
    "name": "get_weather",
    "description": "Gets the current weather for a city.",
    "parameters": {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "City name, e.g. Pune"},
        },
        "required": ["city"],
    },
}
config = types.GenerateContentConfig(
    tools=[types.Tool(function_declarations=[weather_declaration])]
)

question = "Should I carry a jacket in Delhi today?"
contents = [types.Content(role="user", parts=[types.Part(text=question)])]

# 3. First call: the model decides whether it needs a tool
response = client.models.generate_content(
    model=MODEL, contents=contents, config=config
)

tool_call = None
for part in response.candidates[0].content.parts:
    if part.function_call:
        tool_call = part.function_call
        break

if tool_call is None:
    print("Answered directly:", response.text)
else:
    print(f"Model wants to call: {tool_call.name}({dict(tool_call.args)})")

    # 4. YOUR code runs the function
    result = get_weather(**tool_call.args)
    print("Tool returned:", result)

    # 5. Send the result back so the model can write the final answer
    function_response = types.Part.from_function_response(
        name=tool_call.name,
        response={"result": result},
    )
    contents.append(response.candidates[0].content)  # the model's tool request
    contents.append(types.Content(role="user", parts=[function_response]))

    final = client.models.generate_content(
        model=MODEL, contents=contents, config=config
    )
    print("\nFinal answer:", final.text)