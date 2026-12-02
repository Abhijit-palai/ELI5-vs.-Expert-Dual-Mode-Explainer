from model import model , parser
from prompts import eli5_prompt , expert_prompt

from langchain_core.runnables import RunnableParallel, RunnableSequence

parallel_chain = RunnableParallel({
    'eli5_prompt':RunnableSequence(eli5_prompt | model | parser),
    'expert_prompt':RunnableSequence(expert_prompt | model | parser)
})

result = parallel_chain.invoke({'topic':input()})

print(result)