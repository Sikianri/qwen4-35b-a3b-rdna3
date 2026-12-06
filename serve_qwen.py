"""Optional release-compatible rendering and capture for the isolated Strata server."""
import os
import sys
from pathlib import Path

terminal = Path(os.environ.get("QWEN_STRATA_TERMINAL",
                               Path(__file__).resolve().parent / "upstream/strata-hip-src/terminal"))
sys.path.insert(0, str(terminal))
from serve import server

generate = server.StrataEngine.generate
render = server.Service.render_prompt


def release_tool_descriptor(tool):
    # llama.cpp omits strict=false when serializing tools into this model's Jinja prompt.
    # The descriptor used to validate and execute the call still belongs to the API handler.
    if not isinstance(tool, dict) or tool.get("type", "function") != "function":
        return tool
    fn = tool.get("function", tool)
    if not isinstance(fn, dict) or fn.get("strict") is not False:
        return tool
    descriptor = {k: v for k, v in fn.items() if k != "strict"}
    return {**tool, "function": descriptor} if "function" in tool else descriptor


def render_release_tools(self, messages, tools, kwargs):
    display = [release_tool_descriptor(t) for t in tools] if tools else tools
    return render(self, messages, display, kwargs)


def record(self, ids, *args, **kwargs):
    try:
        f = os.open(os.environ["QWEN_WARM_IDS"], os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600)
    except FileExistsError:
        pass
    else:
        with os.fdopen(f, "w") as stream:
            stream.write(" ".join(map(str, ids)) + "\n")
    yield from generate(self, ids, *args, **kwargs)


if __name__ == "__main__":
    if os.environ.get("QWEN_RELEASE_TOOL_RENDER") == "1":
        server.Service.render_prompt = render_release_tools
    if os.environ.get("QWEN_WARM_IDS"):
        server.StrataEngine.generate = record
    server.main()
