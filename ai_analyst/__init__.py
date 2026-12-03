"""ai-analyst — AI-асистент продуктового аналітика (pandas + LLM)."""
from .assistant import Analyst, Result, check_code, run_code
from .facts import Metric, build_facts, decompose_change
from .llm import LLMClient, LLMError
from .profile import profile_table, read_raw
from .verify import fact_check

__all__ = ["Analyst", "Result", "Metric", "LLMClient", "LLMError", "build_facts", "decompose_change",
           "profile_table", "read_raw", "fact_check", "check_code", "run_code"]
__version__ = "0.1.0"
