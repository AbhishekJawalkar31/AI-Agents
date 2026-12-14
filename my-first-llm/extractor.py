from typing import Literal

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field

load_dotenv()
client = genai.Client()


# 1. Describe the exact shape of the output you want
class ReviewAnalysis(BaseModel):
    sentiment: Literal["positive", "neutral", "negative", "mixed"]
    positives: list[str] = Field(description="Things the customer liked")
    complaints: list[str] = Field(description="Things the customer disliked")
    rating_out_of_5: int = Field(description="Estimated star rating from 1 to 5")
    mentions_price: bool = Field(description="true if customer mentions price or false")


review = """
I planned a 1 day trip to a water park. The ticket price was ok ok which was of ₹1049, food was not that great, rides were awesome and we the group of 7 friends enjoyed that day.
"""

# 2. Ask the model, telling it to follow that shape
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=f"Extract information from this customer review:\n\n{review}",
    config={
        "response_mime_type": "application/json",
        "response_json_schema": ReviewAnalysis.model_json_schema(),
    },
)

print("Raw text from the model:")
print(response.text)

# 3. Turn the JSON text into a real Python object
result = ReviewAnalysis.model_validate_json(response.text)

# 4. Now your code can use it
print("\nUsing it in code:")
print("Sentiment:", result.sentiment)
print("Complaints:")
for complaint in result.complaints:
    print(" -", complaint)

if result.sentiment in ("negative", "mixed"):
    print("-> Flag this review for the support team")