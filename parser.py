from langchain_core.output_parsers import PydanticOutputParser
from model import LearningPath


parser = PydanticOutputParser(pydantic_object=LearningPath)
