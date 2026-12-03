
"""Build and evaluate a ChromaDB retrieval-augmented policy assistant."""


from pathlib import Path
import re
import mock_llm
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions

from llm_client import call_llm


POLICY_DIR = Path("data/policies")
RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "rag_eval.csv"

FALLBACK = "I don't have enough information to answer that."
RAG_STATE = {
    "client": None,
    "collection": None,
    "threshold": None,
}

EMBEDDING_FUNCTION = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks using the required character positions."""
    chunks = []
    step = size - overlap
    start = 0

    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step

    return chunks



def build_vector_store(size=400, overlap=60, collection_name="policy_chunks"):
    """Create an in-memory cosine-distance ChromaDB collection from policy files."""
    client = chromadb.Client()

    # Delete the previous collection if it exists.
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        embedding_function=EMBEDDING_FUNCTION,
        metadata={"hnsw:space": "cosine"},
    )

    ids = []
    documents = []
    metadatas = []

    for policy_path in sorted(POLICY_DIR.glob("*.txt")):
        text = policy_path.read_text(encoding="utf-8")
        chunks = chunk_text(text, size=size, overlap=overlap)

        for chunk_number, chunk in enumerate(chunks):
            ids.append(f"{policy_path.stem}_{chunk_number}")
            documents.append(chunk)
            metadatas.append({
                "source": policy_path.name,
                "chunk": chunk_number,
            })

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
    )

    return client, collection, len(documents)



def retrieve(collection, query, k=3):
    """Retrieve the top matching policy chunks with cosine similarity scores."""
    result = collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []

    for document, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        retrieved.append({
            "source": metadata["source"],
            "chunk": metadata["chunk"],
            "similarity": 1 - distance,
            "text": document,
        })

    return retrieved


def keyword_baseline(question, policy_files):
    """Find the policy file with the most shared non-stop words."""
    question_words = (
        set(re.findall(r"[a-z]+", question.lower()))
        - mock_llm.STOP
    )

    scores = {}

    for policy_path in sorted(policy_files):
        policy_text = policy_path.read_text(encoding="utf-8")
        policy_words = (
            set(re.findall(r"[a-z]+", policy_text.lower()))
            - mock_llm.STOP
        )

        scores[policy_path.name] = len(
            question_words & policy_words
        )

    # Highest score wins; alphabetical filename breaks ties.
    best_file = min(
        scores,
        key=lambda name: (-scores[name], name)
    )

    return best_file, scores[best_file]


def build_context(chunks):
    """Format retrieved chunks with their source filenames."""
    return "\n\n".join(
        f"[{chunk['source']}]\n{chunk['text']}"
        for chunk in chunks
    )



def answer_grounded(question, chunks, threshold):
    """Answer from retrieved context only when top-1 similarity meets the threshold."""
    if not chunks or chunks[0]["similarity"] < threshold:
        return FALLBACK

    context = build_context(chunks)

    system_message = """
POLICY ASSISTANT

Answer the question using only the context below.
Do not use outside knowledge or invent policy details.
If the context does not contain enough information,
say that you do not have enough information to answer.
""".strip()

    user_message = (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}"
    )

    return call_llm([
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ])

def answer(question):
    """Return a policy-grounded answer and its source filenames."""
    collection = RAG_STATE["collection"]
    threshold = RAG_STATE["threshold"]

    if collection is None or threshold is None:
        raise RuntimeError(
            "The policy retrieval system has not been initialized."
        )

    chunks = retrieve(collection, question, k=3)

    if not chunks or chunks[0]["similarity"] < threshold:
        return FALLBACK, []

    response = answer_grounded(question, chunks, threshold)

    sources = list(dict.fromkeys(
        chunk["source"] for chunk in chunks
    ))

    return response, sources

def answer_ungrounded(question):
    """Answer using the intentionally ungrounded policy-assistant prompt."""
    messages = [
        {
            "role": "system",
            "content": "POLICY ASSISTANT. Answer the question.",
        },
        {
            "role": "user",
            "content": question,
        },
    ]

    return call_llm(messages)



def run_evaluation(collection, questions):
    """Evaluate all questions using grounded and ungrounded prompts."""

    records = []
    retrieved_results = []

    # Step 1: Retrieve the top 3 chunks for all 16 questions.
    for _, row in questions.iterrows():
        chunks = retrieve(
            collection,
            row["question"],
            k=3,
        )
        retrieved_results.append(chunks)

    # Step 2: Separate answerable and unanswerable questions.
    answerable_indices = [
        i for i, row in questions.iterrows()
        if pd.notna(row["expected_file"])
        and str(row["expected_file"]).strip()
    ]

    unanswerable_indices = [
        i for i, row in questions.iterrows()
        if pd.isna(row["expected_file"])
        or not str(row["expected_file"]).strip()
    ]

    # Step 3: Collect top-1 similarity scores.
    answerable_scores = [
        retrieved_results[i][0]["similarity"]
        for i in answerable_indices
    ]

    unanswerable_scores = [
        retrieved_results[i][0]["similarity"]
        for i in unanswerable_indices
    ]

    # Step 4: Calculate the rejection threshold.
    threshold = (
        min(answerable_scores) + max(unanswerable_scores)
    ) / 2

    print("\nSIMILARITY CALIBRATION")
    print("Answerable minimum:", min(answerable_scores))
    print("Answerable maximum:", max(answerable_scores))
    print("Unanswerable minimum:", min(unanswerable_scores))
    print("Unanswerable maximum:", max(unanswerable_scores))
    print("Rejection threshold:", threshold)

    # Step 5: Generate grounded and ungrounded answers.
    for position, (_, row) in enumerate(questions.iterrows()):

        question = row["question"]
        expected_file = row["expected_file"]
        chunks = retrieved_results[position]

        top1_source = (
            chunks[0]["source"] if chunks else None
        )

        top1_similarity = (
            chunks[0]["similarity"] if chunks else None
        )

        # Check whether the expected policy appears in the top 3.
        hit_at_3 = (
            expected_file in [
                chunk["source"] for chunk in chunks
            ]
            if pd.notna(expected_file)
            and str(expected_file).strip()
            else False
        )

        # Apply the calibrated threshold.
        grounded_answer = answer_grounded(
            question,
            chunks,
            threshold,
        )

        # Run the intentionally ungrounded comparison.
        ungrounded_answer = answer_ungrounded(question)

        records.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": top1_source,
            "top1_similarity": top1_similarity,
            "hit_at_3": hit_at_3,
            "grounded_answer": grounded_answer,
            "ungrounded_answer": ungrounded_answer,
        })

    return pd.DataFrame(records), threshold




def evaluate_chunk_size(questions, size, overlap):
    """Measure retrieval and answer quality using a specified chunk size."""
    client, collection, chunk_count = build_vector_store(
        size=size,
        overlap=overlap,
        collection_name=f"policy_chunks_{size}_{overlap}",
    )

    answerable = questions[
        questions["expected_file"].notna()
        & (questions["expected_file"].astype(str).str.strip() != "")
    ]

    fact_retrieved = 0
    correct_answers = 0

    for _, row in answerable.iterrows():
        chunks = retrieve(
            collection,
            row["question"],
            k=3,
        )

        expected_fact = str(row["expected_fact"]).lower()

        combined_context = " ".join(
            chunk["text"].lower()
            for chunk in chunks
        )

        if expected_fact in combined_context:
            fact_retrieved += 1

        answer = answer_grounded(
            row["question"],
            chunks,
            threshold=float("-inf"),
        )

        normalized_fact = re.sub(
            r"\s+", " ", expected_fact
        ).strip().casefold()

        normalized_answer = re.sub(
            r"\s+", " ", answer
        ).strip().casefold()

        if normalized_fact in normalized_answer:
            correct_answers += 1

    return {
        "chunk_size": size,
        "overlap": overlap,
        "chunk_count": chunk_count,
        "expected_fact_in_top3": fact_retrieved,
        "grounded_answers_correct": correct_answers,
        "answerable_questions": len(answerable),
    }


def main():
    """Build the policy store, run retrieval evaluation and compare chunk sizes."""
    policy_files = sorted(POLICY_DIR.glob("*.txt"))

    print("Policy files:", len(policy_files))

    # Build the primary 400/60 vector store.
    client, collection, chunk_count = build_vector_store(
        size=400,
        overlap=60,
    )

    print("400/60 policy chunks:", chunk_count)

    questions = pd.read_csv(
        RAW_DIR / "policy_eval.csv"
    )

    print("Evaluation questions:", len(questions))

    # Reset the mock before the main evaluation.
    import mock_llm
    mock_llm.reset()

    evaluation, threshold = run_evaluation(
    collection,
    questions,
    )

    RAG_STATE["client"] = client
    RAG_STATE["collection"] = collection
    RAG_STATE["threshold"] = threshold

    evaluation.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nMAIN RETRIEVAL EVALUATION")
    print("Saved:", OUTPUT_FILE)
    print("Top-3 retrieval hits:", evaluation["hit_at_3"].sum())
    answerable_mask = (
        evaluation["expected_file"].notna()
        & (evaluation["expected_file"].astype(str).str.strip() != "")
    )

    answerable_results = evaluation[answerable_mask]

    top1_correct = (
        answerable_results["top1_source"]
        == answerable_results["expected_file"]
    ).sum()

    print(
        "Top-1 retrieval hits:",
        f"{top1_correct}/{len(answerable_results)}"
    )

    keyword_correct = 0

    for _, row in answerable_results.iterrows():
        predicted_file, _ = keyword_baseline(
            row["question"],
            policy_files
        )

        if predicted_file == row["expected_file"]:
            keyword_correct += 1

    print(
        "Keyword baseline top-1 accuracy:",
        f"{keyword_correct}/{len(answerable_results)}"
    )
    # Report grounded answers and unanswerable questions.
    answerable = questions[
        questions["expected_file"].notna()
        & (questions["expected_file"].astype(str).str.strip() != "")
    ]

    unanswerable = questions[
        questions["expected_file"].isna()
        | (questions["expected_file"].astype(str).str.strip() == "")
    ]

    print("Answerable questions:", len(answerable))
    print("Unanswerable questions:", len(unanswerable))

    fallback_count = sum(
        answer == FALLBACK
        for answer in evaluation.loc[
            unanswerable.index,
            "grounded_answer",
        ]
    )

    print("Exact fallback responses:", fallback_count)

    ungrounded_answers = evaluation["ungrounded_answer"].unique()

    print(
        "Distinct ungrounded answers:",
        len(ungrounded_answers),
    )


    # Compare the smaller 200/30 chunking configuration.
    mock_llm.reset()

    comparison = evaluate_chunk_size(
        questions,
        size=200,
        overlap=30,
    )

    print("\nCHUNK SIZE COMPARISON")
    print(comparison)




if __name__ == "__main__":
    main()
