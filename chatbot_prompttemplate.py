import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# in-memory history (renamed, so we don't overwrite LangChain's classes)
chat_history = []

llm = ChatOpenAI(
    model="gpt-4o-mini",
    openai_api_key=OPENAI_API_KEY,
    temperature=0,
)

prompt = PromptTemplate.from_template(
    """You are a helpful AI assistant chatbot.
Give a 100% correct and clear answer.

Conversation so far:
{history}

User query: {con}
"""
)

print("Type 'exit' to quit.\n")

while True:
    con = input("Enter your query: ").strip()

    if not con:
        print("⚠️  Please type something.")
        continue

    if con.lower() in ("exit", "quit"):
        print("Goodbye! 👋")
        break

    # build the final prompt text using the template + current history
    history_text = "\n".join(chat_history)
    final_prompt = prompt.format(history=history_text, con=con)

    response = llm.invoke(final_prompt)

    print(f"Bot: {response.content}\n")

    # append this turn to history so it's remembered next time
    chat_history.append(f"User: {con}")
    chat_history.append(f"Bot: {response.content}")
