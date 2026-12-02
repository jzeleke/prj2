
# ==========================================
# Project 2: Build Your Own Web-Based LLM App
# Question 1 and Question 4
# ==========================================

# 1. Import libraries
import streamlit as st
import io
import re

from google import genai

from pypdf import PdfReader
from docx import Document
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 2. Set up the Streamlit page
# ==========================================

st.set_page_config(
    page_title="Project 2 Gemini",
    page_icon="",
    layout="wide"
)

st.title("Input to AI")

st.write(
    "Enter a question and upload a document "
    "if you want the AI to use it as context."
)


# ==========================================
# 3. Question input
# ==========================================

question = st.text_input("Enter your question:")


# ==========================================
# 4. Document uploader
# ==========================================

uploaded_file = st.file_uploader(
    "Upload attachment:",
    type=["txt", "pdf", "docx", "html"]
)


# ==========================================
# GEMINI SETUP
# ==========================================

GEMINI_MODEL = "gemini-3.5-flash-lite"


def get_gemini_client():

    api_key = st.secrets["GEMINI_API_KEY"]

    client = genai.Client(
        api_key=api_key
    )

    return client


# ==========================================
# FUNCTION 1: Read the uploaded document
# ==========================================

def read_document(uploaded_file):

    file_name = uploaded_file.name.lower()

    # Read PDF files
    if file_name.endswith(".pdf"):

        pdf = PdfReader(
            io.BytesIO(uploaded_file.getvalue())
        )

        text = ""

        for page in pdf.pages:
            text += page.extract_text() or ""

        return text

    # Read Word documents
    elif file_name.endswith(".docx"):

        document = Document(
            io.BytesIO(uploaded_file.getvalue())
        )

        text = ""

        for paragraph in document.paragraphs:
            text += paragraph.text + "\n"

        return text

    # Read plain text files
    elif file_name.endswith(".txt"):

        return uploaded_file.getvalue().decode(
            "utf-8",
            errors="ignore"
        )

    # Read HTML files
    elif file_name.endswith(".html"):

        html = uploaded_file.getvalue().decode(
            "utf-8",
            errors="ignore"
        )

        soup = BeautifulSoup(
            html,
            "html.parser"
        )

        return soup.get_text(
            separator=" ",
            strip=True
        )

    else:
        return ""


# ==========================================
# FUNCTION 2: Split document into smaller chunks
# ==========================================

def split_text(text, chunk_size=1000, overlap=200):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# ==========================================
# FUNCTION 3: Find relevant document sections
# ==========================================

def find_relevant_chunks(question, chunks):

    if not chunks:
        return ""

    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    chunk_vectors = vectorizer.fit_transform(
        chunks
    )

    question_vector = vectorizer.transform(
        [question]
    )

    similarities = cosine_similarity(
        question_vector,
        chunk_vectors
    ).flatten()

    # Select the 5 most relevant chunks
    top_indices = similarities.argsort()[-5:][::-1]

    relevant_text = ""

    for index in top_indices:

        if similarities[index] > 0:

            relevant_text += (
                chunks[index] + "\n\n"
            )

    return relevant_text


# ==========================================
# FUNCTION 4: Ask Gemini
# ==========================================

def ask_gemini(question, context):

    if context:

        prompt = f"""
You are an AI assistant that answers questions
using information from an uploaded document.

Use the document context below to answer the question.

If the answer is not found in the document,
clearly say that the document does not provide
enough information.

Do not make up information.

DOCUMENT CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    else:

        prompt = f"""
You are a helpful AI assistant.

Answer the following question clearly and accurately.

QUESTION:
{question}

ANSWER:
"""

    # Send the prompt to Gemini
    client = get_gemini_client()

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    return response.text


# ==========================================
# FUNCTION 5: Generate abbreviation index
# ==========================================

def generate_abbreviation_index(document_text):

    chunks = split_text(
        document_text,
        chunk_size=3000,
        overlap=300
    )

    all_abbreviations = {}

    client = get_gemini_client()

    # Ask Gemini to find abbreviations
    for chunk in chunks:

        prompt = f"""
You are extracting abbreviations from a scientific
research article.

Find abbreviations that are explicitly defined
in the text.

Definitions usually appear in this format:

Full term (ABBR)

For example:
weighted degree centrality (WDC)

The correct output is:
WDC: weighted degree centrality

IMPORTANT:
- Put the abbreviation first.
- Put the full term after the colon.
- Do not use "ABR" as a placeholder.
- Do not reverse the abbreviation and full term.
- Do not guess or invent definitions.
- Only include definitions found in this text.
- If no abbreviation is defined, return NONE.

TEXT:
{chunk}

ABBREVIATION INDEX:
"""

        # Send the prompt to Gemini
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        answer = response.text or ""

        # Extract abbreviation-definition pairs
        pattern = (
            r"^\s*[-•*]?\s*"
            r"([A-Z][A-Z0-9\-]{1,14})"
            r"\s*:\s*(.+?)\s*$"
        )

        matches = re.findall(
            pattern,
            answer,
            re.MULTILINE
        )

        for abbreviation, full_term in matches:

            abbreviation = abbreviation.strip()
            full_term = full_term.strip()

            # Ignore invalid or placeholder results
            if abbreviation == "ABR":
                continue

            if full_term.upper() == abbreviation:
                continue

            if abbreviation not in all_abbreviations:

                all_abbreviations[abbreviation] = (
                    full_term
                )

    # Return a message if nothing was found
    if not all_abbreviations:

        return (
            "No abbreviation definitions were found. "
            "Try another article or check whether "
            "the PDF contains selectable text."
        )

    # Format the final abbreviation index
    final_index = ""

    for abbreviation in sorted(all_abbreviations):

        full_term = all_abbreviations[abbreviation]

        final_index += (
            f"- {abbreviation}: {full_term}\n"
        )

    return final_index


# ==========================================
# 6. Submit buttons
# ==========================================

# Regular question-and-answer button
if st.button("Ask AI"):

    if not question.strip():

        st.warning(
            "Please enter a question."
        )

    else:

        try:

            context = ""

            if uploaded_file is not None:

                with st.spinner(
                    "Reading your document..."
                ):

                    document_text = read_document(
                        uploaded_file
                    )

                if document_text.strip():

                    chunks = split_text(
                        document_text
                    )

                    context = find_relevant_chunks(
                        question,
                        chunks
                    )

            with st.spinner(
                "Gemini is thinking..."
            ):

                answer = ask_gemini(
                    question,
                    context
                )

            st.subheader("AI Response:")

            st.write(answer)

        except Exception as e:

            st.error(
                f"Something went wrong: {e}"
            )


# ==========================================
# Abbreviation index button
# ==========================================

if st.button("Generate Abbreviation Index"):

    if uploaded_file is None:

        st.warning(
            "Please upload a research article first."
        )

    else:

        try:

            with st.spinner(
                "Gemini is reading the article "
                "and finding abbreviations..."
            ):

                document_text = read_document(
                    uploaded_file
                )

                index = generate_abbreviation_index(
                    document_text
                )

            st.subheader("Abbreviation Index")

            st.write(index)

        except Exception as e:

            st.error(
                f"Something went wrong: {e}"
            )
