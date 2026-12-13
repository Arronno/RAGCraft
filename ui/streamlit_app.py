"""
Provide document uploads and chat through the RAGCraft API.
"""

import os
import httpx
import streamlit as st

from dotenv import load_dotenv


def post_to_api(api_url: str, path: str, **request_data) -> dict | None:
    """
    Send an action to FastAPI and show an actionable message if it fails.
    """
    try:
        response = httpx.post(url=f"{api_url}{path}", timeout=150, **request_data)
    except httpx.TimeoutException:
        st.error(body="The API took too long to respond. Try again shortly.")
        return None
    except httpx.RequestError:
        st.error(body="Could not reach the API. Check that FastAPI is running.")
        return None

    try:
        payload = response.json()
    except ValueError:
        payload = None

    if response.is_success and isinstance(payload, dict):
        return payload

    detail = payload.get("detail") if isinstance(payload, dict) else None
    st.error(
        body=detail
        if isinstance(detail, str)
        else f"The API request failed (HTTP {response.status_code})."
    )
    return None


def render_message(role: str, text: str, sources: list[dict] | None = None) -> None:
    """
    Show a chat message and its cited filenames and page numbers.
    """
    with st.chat_message(name=role):
        if role == "user":
            st.text(body=text)
        else:
            st.markdown(body=text)
        if sources:
            with st.expander(label=f"Sources · {len(sources)}"):
                for source in sources:
                    page_number = source.get("page_number")
                    page = f" · Page {page_number}" if page_number is not None else ""
                    st.text(body=f"[{source['citation']}] {source['filename']}{page}")


def main() -> None:
    """
    Render the upload sidebar and document chat.
    """
    load_dotenv()
    api_url = (os.getenv(key="RAGCRAFT_API_URL") or "http://127.0.0.1:8000").rstrip("/")
    st.set_page_config(
        page_title="RAGCraft", layout="centered", initial_sidebar_state="expanded"
    )
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("upload_version", 0)

    with st.sidebar:
        st.header(body="Documents")
        files = st.file_uploader(
            label="Choose PDF, TXT, or Markdown files",
            type=["pdf", "txt", "md", "markdown"],
            accept_multiple_files=True,
            key=f"documents_{st.session_state.upload_version}",
        )
        if st.button(
            label="Index documents", type="primary", width="stretch", disabled=not files
        ):
            multipart = [
                (
                    "files",
                    (
                        file.name,
                        file.getvalue(),
                        file.type or "application/octet-stream",
                    ),
                )
                for file in files
            ]
            with st.spinner(text="Indexing documents…"):
                result = post_to_api(
                    api_url=api_url, path="/documents", files=multipart
                )
            if result is not None:
                st.session_state.last_upload = result
                st.session_state.upload_version += 1
                st.rerun()
        if last_upload := st.session_state.get("last_upload"):
            st.success(body="Documents indexed")
            st.caption(body=f"Chunks created · {last_upload['chunk_count']}")
            for filename in last_upload["filenames"]:
                st.text(body=filename)

        st.divider()
        if st.button(
            label="Clear chat", width="stretch", disabled=not st.session_state.messages
        ):
            st.session_state.messages.clear()
            st.rerun()

    st.title(body="RAGCraft")
    st.caption(
        body="Ask questions about your documents and see the sources behind each answer."
    )

    messages = st.session_state.messages
    if not messages:
        with st.container(border=True):
            st.markdown(body="**Ask your first question**")
            st.caption(
                body="Add documents from the sidebar, or ask about files already indexed."
            )

    for message in messages:
        render_message(
            role=message["role"], text=message["text"], sources=message.get("sources")
        )

    question = st.chat_input(placeholder="Ask about your documents…")
    if question and (question := question.strip()):
        render_message(role="user", text=question)
        with st.spinner(text="Searching your documents…"):
            result = post_to_api(
                api_url=api_url, path="/query", json={"question": question}
            )
        if result is not None:
            messages.append({"role": "user", "text": question})
            messages.append(
                {
                    "role": "assistant",
                    "text": result["answer"],
                    "sources": result["sources"],
                }
            )
            st.rerun()


if __name__ == "__main__":
    main()
