# PDF RAG with web search fallback

1. Python 3.10+ and Tesseract OCR must be installed.
2. `python -m venv .venv` and activate it.
3. `pip install -r requirements.txt`
4. API keys: `GOOGLE_API_KEY` (Google AI Studio) and `TAVILY_API_KEY` (tavily.com).
   Set them as environment variables, or type them when asked.
5. Web UI: `streamlit run app.py`. Notebook: open `pdf_rag_langgraph2.ipynb` and Run All.
