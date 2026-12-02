from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.runnables import RunnableParallel
from dotenv import load_dotenv

load_dotenv()



