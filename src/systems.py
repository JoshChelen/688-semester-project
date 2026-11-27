"""The three QA systems. Each takes a question dict and returns one result row.

Result row format (what run.py saves and evaluate.py grades):
    {"question_id", "prediction", "retrieved_chunk_ids" (None if no retrieval),
     "input_tokens", "output_tokens", "latency_s", "llm_calls", "stop_reasons"}
"""

import time
from functools import lru_cache, partial

from llm import ask, json_schema
from retriever import retrieve

# Chunks retrieved per search (same k the midterm recall@5 numbers used).
K = 5

# Shared by every system, so all answers are graded on the same footing.
# EM/F1 compare against short gold answers, so the "answer" field must be just the answer.
ANSWER_INSTRUCTIONS = (
    "Reply in JSON with a single field, \"answer\". "
    "The answer must be only the short answer itself: a name, date, number, or short phrase of a few words, "
    "with no explanation, hedging, or extra words (write \"25 laps\", not \"My best guess is 25 laps\"). "
    "Give only the value asked for; do not restate the question or its subject "
    "(for \"What is the population of Paris?\" write \"2.1 million\", not \"Paris has 2.1 million people\"). "
    "For a yes/no question, the answer is only \"yes\" or \"no\". "
    "Always give your best guess, even if you are unsure; never say you don't know."
)
ANSWER_SCHEMA = json_schema(answer="string")


def answer_of(result):
    """The answer string from an LLM result ("" if the reply was cut off or refused)."""
    return result.data["answer"].strip() if result.data else ""


def make_row(question, prediction, llm_results, retrieved_chunk_ids=None, retrieval_s=0.0, **extra):
    """Combine one or more LLM calls (and any retrieval time) into a single result row.

    `extra` holds system-specific details worth saving, like Multi-Hop's sub-questions.
    """
    return {
        **extra,
        "question_id": question["question_id"],
        "prediction": prediction,
        "retrieved_chunk_ids": retrieved_chunk_ids,
        "input_tokens": sum(r.input_tokens for r in llm_results),
        "output_tokens": sum(r.output_tokens for r in llm_results),
        "latency_s": sum(r.latency_s for r in llm_results) + retrieval_s,
        "llm_calls": len(llm_results),
        "stop_reasons": [r.stop_reason for r in llm_results],
    }


# ---------------------------------------------------------------- 1. No Retrieval

NO_RETRIEVAL_SYSTEM = (
    "You answer trivia questions from your own knowledge. " + ANSWER_INSTRUCTIONS
)


def no_retrieval(question):
    """Closed book: the model answers from memory alone."""
    result = ask(NO_RETRIEVAL_SYSTEM, question["question"], schema=ANSWER_SCHEMA)
    return make_row(question, answer_of(result), [result])


# ---------------------------------------------------------------- retrieval helpers

@lru_cache(maxsize=1)
def _warm_up_retriever():
    """Load the embedding model and index once, so loading isn't counted in a question's time."""
    retrieve("warm up", k=1)


def timed_retrieve(query, k=K):
    """retrieve() plus how long the search took, in seconds."""
    _warm_up_retriever()
    start = time.perf_counter()
    hits = retrieve(query, k)
    return hits, time.perf_counter() - start


def format_passages(chunks):
    """Number the chunks for the prompt. Each chunk's text already starts with "Title: ..."."""
    return "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(chunks, start=1))


# Shared by both RAG systems, so the only difference between them is what they search for.
RAG_SYSTEM = (
    "You answer questions using the Wikipedia passages provided with each question. "
    "Base your answer on the passages. If they do not contain the answer, use your own knowledge "
    "to give your best guess; never answer that the passages do not contain it. "
    + ANSWER_INSTRUCTIONS
)


def answer_from_passages(question, chunks):
    """The final answering step both RAG systems share: passages + question -> answer."""
    user = f"Passages:\n\n{format_passages(chunks)}\n\nQuestion: {question['question']}"
    return ask(RAG_SYSTEM, user, schema=ANSWER_SCHEMA)


# ---------------------------------------------------------------- 2. Classic RAG

def classic_rag(question, k=K):
    """One search with the original question, then answer from the top-k chunks."""
    hits, retrieval_s = timed_retrieve(question["question"], k)
    result = answer_from_passages(question, hits)
    return make_row(
        question, answer_of(result), [result],
        retrieved_chunk_ids=[h["chunk_id"] for h in hits],
        retrieval_s=retrieval_s,
    )


# ---------------------------------------------------------------- 3. Multi-Hop RAG
#
# Step by step: the first search is the original question (exactly what Classic RAG
# retrieves), then each later search is a simple sub-question written using what the
# earlier searches found. For "What is the population of the city where the
# Akademisches Kunstmuseum is?":
#   search 1: the original question                    -> passages -> "Bonn"
#   search 2: "What is the population of Bonn?"        -> passages -> "over 300,000"
#   done     -> final answer from all passages found.
#
# Starting with the original question means Multi-Hop never retrieves less than Classic
# RAG; the sub-questions only add to it. The final answer uses the same
# answer_from_passages() as Classic RAG, so the only difference is the extra searches.

MAX_SEARCHES = 4  # the original question + up to 3 sub-questions

STEP_SYSTEM = (
    "You are answering a complex question by searching Wikipedia one simple question at a time. "
    "You are given the original question, the facts found so far, and passages retrieved for the "
    "latest search. Reply in JSON with three fields:\n"
    "- \"search_answer\": a short answer to the latest search question, from the passages "
    "(your best guess if they don't contain it).\n"
    "- \"done\": true if the facts found so far are enough to answer the original question, else false.\n"
    "- \"next_question\": if not done, the next simple sub-question to search for; if done, an empty string. "
    "A good sub-question asks about one entity or fact. Keep the specific names from the original "
    "question, and use the facts you have found to name entities directly "
    "(\"What is the population of Bonn?\", not \"What is the population of the city?\")."
)
STEP_SCHEMA = json_schema(search_answer="string", done="boolean", next_question="string")


def format_facts(searches, search_answers):
    if not search_answers:
        return "(none yet)"
    return "\n".join(f"- {q} -> {a}" for q, a in zip(searches, search_answers))


def multi_hop_rag(question):
    """Search the question, then sub-questions one at a time; answer from all passages found."""
    llm_results = []
    searches, search_answers = [], []
    chunks, seen_ids = [], set()
    retrieval_s = 0.0

    next_question = question["question"]  # search 1 is the original question
    for _ in range(MAX_SEARCHES):
        searches.append(next_question)
        hits, seconds = timed_retrieve(next_question)
        retrieval_s += seconds
        for h in hits:  # keep every new chunk, in the order found
            if h["chunk_id"] not in seen_ids:
                seen_ids.add(h["chunk_id"])
                chunks.append(h)

        user = (
            f"Original question: {question['question']}\n\n"
            f"Facts found so far:\n{format_facts(searches, search_answers)}\n\n"
            f"Latest search: {next_question}\n\n"
            f"Passages for the latest search:\n\n{format_passages(hits)}"
        )
        step = ask(STEP_SYSTEM, user, schema=STEP_SCHEMA)
        llm_results.append(step)
        if not step.data:  # reply cut off or refused: stop searching, answer with what we have
            break
        search_answers.append(step.data["search_answer"].strip())

        candidate = step.data["next_question"].strip()
        # Stop when the model says it's done, gives no next question, or repeats itself.
        if step.data["done"] or not candidate or candidate in searches:
            break
        next_question = candidate

    final = answer_from_passages(question, chunks)
    llm_results.append(final)
    return make_row(
        question, answer_of(final), llm_results,
        retrieved_chunk_ids=[c["chunk_id"] for c in chunks],
        retrieval_s=retrieval_s,
        searches=searches,
        search_answers=search_answers,
    )


SYSTEMS = {
    "no_retrieval": no_retrieval,
    "classic_rag": classic_rag,
    # Control: Classic RAG given as many chunks as Multi-Hop typically reads (2 hops x 5).
    # If Multi-Hop beats this too, its gain comes from smarter searching, not just more text.
    "classic_rag_k10": partial(classic_rag, k=10),
    "multi_hop_rag": multi_hop_rag,
}
