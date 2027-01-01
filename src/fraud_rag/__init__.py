"""Question answering over official Turkish publications about banking fraud."""

import os

# LangChain can send every question to an external tracing service. Questions may
# contain personal data, so tracing stays off even if the machine enables it.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

__version__ = "0.2.0"
