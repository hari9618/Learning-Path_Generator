import streamlit as st
from model import LearningPath
from parser import parser
from prompt import prompt, get_llm


def generate_learning_path(skill: str) -> LearningPath:
    """
    Builds the full LangChain pipeline:
    Prompt Template → LLM → Output Parser → LearningPath object
    """
    llm = get_llm()
    chain = prompt | llm | parser
    result = chain.invoke({"skill": skill})
    return result


# ── STREAMLIT UI ──────────────────────────────────────────────────────────────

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
