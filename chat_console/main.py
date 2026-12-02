from model import model , parser
from prompts import eli5_prompt , expert_prompt
from langchain_core.messages import HumanMessage , AIMessage
from langchain_core.runnables import RunnableParallel, RunnableSequence

parallel_chain = RunnableParallel({
    'eli5':RunnableSequence(eli5_prompt | model | parser),
    'expert':RunnableSequence(expert_prompt | model | parser)
})


if __name__ == "__main__":
    chat_history = []  # Stores conversation turns
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("Enter a topic or follow-up question: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue

        result = parallel_chain.invoke({
            "content": user_input,
            "chat_messages": chat_history,
        })

        print(f"\n--- ELI5 EXPLANATION ---\n{result['eli5']}")
        print(f"\n--- EXPERT EXPLANATION ---\n{result['expert']}\n")

        # Save turn to memory (keeping ELI5 context or combined summary)
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=result["eli5"]))