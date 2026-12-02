import json
import os
import shutil

import pytest
from mcp import Client

from renderdoc_mcp.server import mcp


class ToolFailed(Exception):
    pass


class Tools:
    def __init__(self, client):
        self.client = client

    async def raw(self, tool, /, **arguments):
        return await self.client.call_tool(tool, arguments)

    async def __call__(self, tool, /, **arguments):
        result = await self.raw(tool, **arguments)
        text = next(c.text for c in result.content if c.type == "text")
        if result.is_error:
            raise ToolFailed(text)
        return json.loads(text)


@pytest.fixture(scope="session")
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="session")
async def tools():
    if not shutil.which("qrenderdoc"):
        pytest.skip("qrenderdoc is not installed")
    async with Client(mcp) as client:
        yield Tools(client)


@pytest.fixture(scope="session")
def vkcube():
    if not shutil.which("vkcube") or not os.environ.get("DISPLAY"):
        pytest.skip("capturing needs vkcube and an X11 display")
    return ["vkcube", "--wsi", "xcb"]


@pytest.fixture(scope="session")
async def capture(tools, vkcube, tmp_path_factory):
    """A single-draw vkcube frame, opened for replay."""
    output = tmp_path_factory.mktemp("captures") / "vkcube"
    result = await tools("capture_program", executable=vkcube[0], args=vkcube[1:], delay_seconds=1,
                         output=str(output))
    return result


@pytest.fixture
async def opened(tools, capture):
    """Reopen the session capture so each test starts from a clean replay."""
    return await tools("open_capture", path=capture["captures"][0]["path"])


@pytest.fixture
async def draw(tools, opened):
    actions = await tools("list_actions", kinds=["Drawcall"])
    return actions["actions"][0]
