"""Streamlit UI. Run with:  streamlit run app.py"""
import hashlib
import os
import uuid
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Ask your PDF", page_icon="📄")
st.title("Ask your PDF")

# Sidebar: API keys (only asked if not already set) and the PDF
with st.sidebar:
    for key in ("GOOGLE_API_KEY", "TAVILY_API_KEY"):
        if not os.environ.get(key):
            value = st.text_input(key, type="password")
            if value:
                os.environ[key] = value
    upload = st.file_uploader("PDF file", type="pdf")

if not (os.environ.get("GOOGLE_API_KEY") and os.environ.get("TAVILY_API_KEY")):
    st.info("Enter both API keys in the sidebar to start.")
    st.stop()
if upload is None:
    st.info("Upload a PDF in the sidebar to start.")
    st.stop()


@st.cache_resource(show_spinner="Reading and indexing the PDF...")
def load_graph(digest, _data):
    import rag  # imported here because it needs the API keys
    path = Path("uploads") / f"{digest}.pdf"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(_data)
    return rag.build_graph(rag.build_index(str(path)))


data = upload.getvalue()
digest = hashlib.sha256(data).hexdigest()[:16]
try:
    graph = load_graph(digest, data)
except Exception as e:
    st.error(f"Could not load the PDF: {e}")
    st.stop()

# A different PDF starts a new chat
if st.session_state.get("digest") != digest:
    st.session_state.update(digest=digest, messages=[], pending=None)


def run(graph_input, config):
    """Run the graph until it finishes or pauses for approval."""
    try:
        with st.spinner("Working..."):
            result = graph.invoke(graph_input, config)
    except Exception as e:
        st.session_state.pending = None
        st.session_state.messages.append({"role": "assistant", "text": f"Error: {e}"})
        return
    if "__interrupt__" in result:
        st.session_state.pending = {"config": config,
                                    "prompt": result["__interrupt__"][0].value}
    else:
        st.session_state.pending = None
        st.session_state.messages.append({"role": "assistant", "text": result["answer"],
                                          "origin": result["origin"],
                                          "sources": result["sources"]})


question = st.chat_input("Ask a question about the PDF",
                         disabled=st.session_state.pending is not None)
if question:
    st.session_state.messages.append({"role": "user", "text": question})
    run({"question": question}, {"configurable": {"thread_id": str(uuid.uuid4())}})
    st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["text"])
        if "origin" in message:
            st.caption(f"Origin: {message['origin']}")
            if message["origin"] == "PDF":
                st.caption("Pages: " + ", ".join(map(str, message["sources"])))
            for url in message["sources"] if message["origin"] == "web" else []:
                st.markdown(f"- {url}")

# Human in the loop: the graph is paused until a button is clicked
if st.session_state.pending:
    from langgraph.types import Command
    pending = st.session_state.pending
    with st.chat_message("assistant"):
        st.write(pending["prompt"].replace(" (yes/no)", ""))
        yes, no = st.columns(2)
        choice = ("yes" if yes.button("Search the web", type="primary") else
                  "no" if no.button("Don't search") else None)
    if choice:
        run(Command(resume=choice), pending["config"])
        st.rerun()
