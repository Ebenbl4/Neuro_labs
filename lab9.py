from langchain_ollama import ChatOllama
from langchain.tools import tool
from langgraph.prebuilt import create_react_agent
from datetime import datetime

chat_model = ChatOllama(
    model="qwen3.5:27b",
    temperature=0.3,
)

@tool("get_current_date", description="Returns the current date and time")
def get_current_date(query: str = "") -> str:
    """Возвращает текущую дату и время."""
    now = datetime.now()
    return now.strftime("Текущая дата: %d.%m.%Y, время: %H:%M:%S")

tools = [get_current_date]

system_prompt = (
    f"Ты полезный ассистент. Для получения текущей даты используй инструмент {tools[0].name}."
)

agent_executor = create_react_agent(chat_model, tools, prompt=system_prompt)

input_message = {
    "role": "user",
    "content": "Какая сегодня дата?"
}

result = agent_executor.invoke({"messages": [input_message]})

for message in result["messages"]:
    message.pretty_print()
