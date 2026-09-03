from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv

load_dotenv(override=True)
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0.3)

try:
    response = llm.invoke("What is LangChain?")
    print("Success response length:", len(response.content) if hasattr(response, 'content') else "unknown")
except Exception as e:
    print("Error:", e)
