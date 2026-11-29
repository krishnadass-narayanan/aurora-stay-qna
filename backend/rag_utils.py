
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [ 
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks, model) -> str:

    rules = """
    1. Grounding & Faithfulness (Threshold >= 0.85): Rely ONLY on the provided Retrieved Policy Information. Do not assume, extrapolate, or use outside knowledge. Every fact or claim in your response must be directly verifiable in the text.
    2. Completeness & Recall (Threshold >= 0.80): Extract and list all conditions, limits, timelines, dollar amounts, percentages, and cancellation/refund rules mentioned in the context. For cancellation/refund requests, explicitly mention the specific deadlines (e.g., 24 hours, 72 hours, Friday, etc.) and who is responsible for handling or approving them (e.g., booking channel vs. hotel).
    3. Accuracy: Match all room types, property codes (like ASH-CHI Loop, ASH-ATL Midtown), rates, fees, and guidelines exactly as stated.
    4. Relevance & Direct Answer (Threshold >= 0.75): Start with a direct, informative answer to the main question in the very first sentence. Eliminate conversational intro fillers (e.g., 'Based on the policy...'). Use structured points or clean spacing for readability.
    5. Conflicting Information: Explicitly highlight any contradictions or conflicts found between different source chunks or property rules.
    6. Handling Gaps & Fallbacks: Based on the above rules, if there is absolutely no matching information available to address the query, in the retrieved context, only then state 'The available policy documents do not contain enough information to answer this question.'.
    """

    prompt = f"""
    You are an AI assistant answering questions about hotel booking terms, cancellation policies, guest conduct, accessibility, resolution guidelines, refunds, additional charges, room and property information based on the policy and other informations provided as context.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    {rules}

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
