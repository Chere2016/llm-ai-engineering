"""A chat page that answers from the 50 Wikipedia articles and shows its sources under every answer.

Run it with:  uv run python app.py     then open http://127.0.0.1:7860 in a browser.
Needs the index (uv run python -m src.retrieval) and Ollama with qwen3:4b-instruct.
Only one program can open the Qdrant folder at a time, so close the notebook's kernel first.
"""

import urllib.parse

import gradio as gr

from src.rag import ask
from src.retrieval import Retriever

retriever = Retriever(reranker="bge")  # load the models once, when the app starts


def wiki_link(title):
    """The Wikipedia address of an article title."""
    return "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))


def sources_block(answer):
    """The sources as Markdown: number, article link, reranker score, and the passage to unfold."""
    if answer.gated:
        return (
            "\n\n*No passage in the articles is close enough to this question, so the model was not asked.*"
        )
    lines = ["\n\n---\n**Sources**"]
    for number, (chunk, score) in enumerate(answer.sources, 1):
        mark = " ✅ cited" if number in answer.cited else ""
        relevance = (
            f" · relevance {score:.2f}" if score is not None else ""
        )  # only the reranker gives a score
        passage = chunk.text.replace("\n", " ")  # the whole chunk, folded until clicked
        lines.append(
            f"<details><summary>[{number}] <a href='{wiki_link(chunk.article)}'>{chunk.article}</a>"
            f"{relevance}{mark}</summary>\n\n{passage}\n</details>"
        )
    lines.append(
        f"\n<sub>{answer.seconds:.1f} s · {answer.input_tokens:,} tokens in, {answer.output_tokens} out</sub>"
    )
    return "\n".join(lines)


def respond(message, history, mode):
    """Called by Gradio for every question. Yields the growing answer, then the answer with its sources.

    Each question is answered on its own: earlier messages in the chat are not sent to the model.
    """
    text = ""
    for piece in ask(message, retriever, mode=mode, stream=True):
        if isinstance(piece, str):
            text += piece
            yield text  # Gradio shows the answer as it is being written
        else:
            yield piece.text + sources_block(piece)  # the finished Answer object


demo = gr.ChatInterface(
    respond,
    title="Ask the machine learning articles",
    description=(
        "Answers come only from 50 Wikipedia articles about machine learning, with numbered citations. "
        "Questions the articles can't answer get \"I don't know\". Runs locally: Qwen3 4B, Qwen3 embeddings and a reranker."
    ),
    additional_inputs=[
        gr.Dropdown(
            ["hybrid+rerank", "hybrid", "dense", "keyword"], value="hybrid+rerank", label="Search method"
        )
    ],
    additional_inputs_accordion="Settings",
    examples=[
        ["Which company holds the patent on dropout?", "hybrid+rerank"],
        ["Why do GANs sometimes produce only a few kinds of images?", "hybrid+rerank"],
        ["Who won the Turing Award in 2024?", "hybrid+rerank"],
    ],
    cache_examples=False,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")  # only this computer can open the page
