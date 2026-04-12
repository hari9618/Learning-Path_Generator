from typing import List
from pydantic import BaseModel, Field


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
