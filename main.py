import os
import streamlit as st
from dotenv import load_dotenv
from typing import List

from pydantic import BaseModel, Field
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables from .env file
load_dotenv()


# ── 1. OUTPUT SCHEMA ──────────────────────────────────────────────────────────
# This defines the structure we want the LLM to return every single time.

class LearningPath(BaseModel):
    learning_stages: List[str] = Field(
        description="Ordered list of learning stages, e.g. Beginner, Intermediate, Advanced"
    )
    key_topics: List[str] = Field(
        description="Important topics the learner should cover across all stages"
    )
    learning_goal_summary: str = Field(
        description="A single sentence summarising the overall learning journey"
    )


# ── 2. OUTPUT PARSER ──────────────────────────────────────────────────────────
# PydanticOutputParser reads our schema and generates format instructions
# that get injected into the prompt so the LLM knows what JSON to return.

parser = PydanticOutputParser(pydantic_object=LearningPath)


# ── 3. PROMPT TEMPLATE ────────────────────────────────────────────────────────
# {skill} = user input
# {format_instructions} = auto-generated JSON schema from the parser above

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


# ── 4. LLM ────────────────────────────────────────────────────────────────────

def get_llm():
    """
    Loads the Google API key from the .env file and initialises
    the Gemini 2.5 Flash model using ChatGoogleGenerativeAI.

    The LLM receives the formatted prompt from the prompt template
    and returns a raw text response, which is then parsed by the
    PydanticOutputParser into a structured LearningPath object.

    Returns:
        ChatGoogleGenerativeAI: a ready-to-use Gemini LLM instance
    """
    api_key = st.secrets.get("GOOGLE_API_KEY") or os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing. Please add it to Streamlit secrets or .env file.")

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key=api_key,
        temperature=1,  # Gemini 2.5 models work best at temperature=1
    )
    return llm


# ── 5. CHAIN ──────────────────────────────────────────────────────────────────
# Full flow: Prompt Template → LLM → Output Parser → Pydantic Object

def generate_learning_path(skill: str) -> LearningPath:
    llm = get_llm()
    chain = prompt | llm | parser
    result = chain.invoke({"skill": skill})
    return result


# ── 6. STREAMLIT UI ───────────────────────────────────────────────────────────
# This section builds the web interface using Streamlit.
# It takes the skill input from the user, calls generate_learning_path(),
# and displays the structured output (stages, topics, summary) on screen.
# st.spinner shows a loading message while the LLM is processing.
# st.error catches and displays any runtime errors gracefully.

st.title("💡Learning Path Generator")
st.write("🔎Enter any skill or topic and get a structured roadmap to learn it.")

skill_input = st.text_input(
    label="What do you want to learn?",
    placeholder="e.g. Data Science, Python, Web Development, Machine Learning"
)

if st.button("Generate Roadmap"):

    if not skill_input.strip():
        st.warning("Please enter a skill name before clicking Generate.")

    else:
        with st.spinner("Generating your learning path, please wait..."):
            try:
                result = generate_learning_path(skill_input.strip())

                st.success("Your learning roadmap is ready!")

                st.subheader("Learning Stages")
                for i, stage in enumerate(result.learning_stages, start=1):
                    st.write(f"{i}. {stage}")

                st.subheader("Key Topics")
                for topic in result.key_topics:
                    st.write(f"- {topic}")

                st.subheader("Goal Summary")
                st.info(result.learning_goal_summary)

            except Exception as e:
                st.error(f"Something went wrong: {e}")
