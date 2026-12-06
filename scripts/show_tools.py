"""Print the actual tool schemas without invoking a model or modifying state."""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agentposttrain import Sandbox

if __name__ == "__main__":
    print(json.dumps(Sandbox.tool_schemas(), ensure_ascii=False, indent=2))
