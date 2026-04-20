import os
from dotenv import load_dotenv

load_dotenv(override=True)

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
DATABASE_URI = os.getenv("DATABASE_URI")
TEXT2SQL_BASE_URL = os.getenv("TEXT2SQL_BASE_URL")
TEXT2SQL_ENDPOINT = os.getenv("TEXT2SQL_ENDPOINT", "/text2sql")
