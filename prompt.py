import os
import streamlit as st
from dotenv import load_dotenv

from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from parser import parser

load_dotenv()


prompt = PromptTemplate(
    template=(
        "You are an expert learning coach.\n"
        "Create a structured, stage-wise learning roadmap for the skill below.\n"
        "Keep it logical and beginner-friendly.\n\n"
        "Skill: {skill}\n\n"
        "{format_instructions}"
    ),
    input_variables=["skill"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)


def get_llm():
    """
    Loads the Google API key from Streamlit secrets (deployment) or
    .env file (local development), whichever is available.

    Returns:
        ChatGoogleGenerativeAI: a ready-to-use Gemini LLM instance
    """
    # Try Streamlit secrets first (used in Streamlit Cloud deployment).
    # Fall back to .env for local VS Code development.
    api_key = None
    try:
        api_key = st.secrets.get("GOOGLE_API_KEY")
    except Exception:
        pass  # st.secrets not available locally — that's fine

    if not api_key:
        api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing. Please add it to Streamlit secrets or .env file.")

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key=api_key,
        temperature=1,  # Gemini 2.5 models work best at temperature=1
    )
    return llm
