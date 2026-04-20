from langchain.agents import create_agent

from src.agent.llm import get_llm, get_text2sql_llm
from src.env_utils import DATABASE_URI
from src.tool.SQLDatabase import SQLDatabase
from src.tool.SQLDatabaseToolkit import SQLDatabaseToolkit
from src.prompt.SQL_AGENT_SYSTEM_PROMPT import SQL_AGENT_SYSTEM_PROMPT


# SQL_AGENT_SYSTEM_PROMPT = """You are an agent designed to interact with a SQL database.
# Given an input question, create a syntactically correct {dialect} query to run, then look at the results and return the answer.
# Unless the user specifies a specific number of examples, query for at most {top_k} results.
# Never execute INSERT, UPDATE, DELETE, DROP, or ALTER statements.
# Always inspect available tables first, then inspect relevant schema, then run query.
# """


def build_sql_agent(database_uri: str):
    if not database_uri:
        raise ValueError("DATABASE_URI 未配置，请在 .env 中设置数据库连接串。")

    db = SQLDatabase.from_uri(database_uri)
    agent_llm = get_llm(temperature=0)
    sql_llm = get_text2sql_llm(
        base_url="http://192.168.100.160:8991",
        endpoint="/text2sql",
    )
    toolkit = SQLDatabaseToolkit(db=db, llm=agent_llm)

    system_message = SQL_AGENT_SYSTEM_PROMPT.format(dialect=db.dialect, top_k=5)

    return create_agent(
        # Agent uses deepseek-chat for reasoning; SQL checker uses text2sql model.
        agent_llm,
        toolkit.get_tools(),
        system_prompt=system_message,
    )


agent = build_sql_agent(DATABASE_URI)