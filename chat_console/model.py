
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.runnables import RunnableParallel
from dotenv import load_dotenv
import os

load_dotenv()

GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')

model = ChatGoogleGenerativeAI(model = 'gemini-3.5-flash-lite',
                               api_key = GOOGLE_API_KEY,
                               temperature = 0.4)

parser = StrOutputParser()
