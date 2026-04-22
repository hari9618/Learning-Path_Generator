import os
import time
import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from parser import parser
from langfuse import get_client

load_dotenv()
langfuse = get_client()

# Fallback if Langfuse is unreachable
FALLBACK_PROMPT = """You are a senior technical curriculum designer.

Create a precise learning roadmap for the skill below.

STRICT RULES:
1. Generate exactly 4 to 5 stages.
   - Each stage MUST be numbered: 'Stage 1: [Skill-specific title]'
2. Generate exactly 12 to 14 key topics total.
   - Include exactly 2 topics as 'Project: [name]'
   - Include exactly 2 topics as 'Tool: [name]'
   - No 'Introduction to X' or 'Overview of Y' topics.
3. learning_goal_summary: 1 sentence, max 15 words, start with action verb.
4. Return ONLY valid JSON. No markdown, no explanation.

Skill: {skill}

{format_instructions}"""

def get_prompt():
    try:
        lf_prompt = langfuse.get_prompt("learning_path_generator")
        template = lf_prompt.prompt
        print("Loaded prompt from Langfuse")
    except Exception as e:
        template = FALLBACK_PROMPT
        print(f"Langfuse unavailable, using fallback prompt: {e}")

    prompt = PromptTemplate(
        template=template,
        input_variables=["skill"],
        partial_variables={
            "format_instructions": parser.get_format_instructions()
        }
    )
    return prompt

def get_llm():
    api_key = None
    try:
        api_key = st.secrets.get("GOOGLE_API_KEY")
    except Exception:
        pass

    if not api_key:
        api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing. Add it to Streamlit secrets or .env file."
        )

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key=api_key,
        temperature=0.2
    )
    return llm

def generate_with_retry(chain, skill, retries=3, wait=5):
    for attempt in range(retries):
        try:
            return chain.invoke({"skill": skill})
        except Exception as e:
            if "503" in str(e) or "UNAVAILABLE" in str(e):
                if attempt < retries - 1:
                    time.sleep(wait)
                else:
                    raise Exception(
                        "Gemini is overloaded right now. "
                        "Please wait a minute and try again."
                    )
            else:
                raise