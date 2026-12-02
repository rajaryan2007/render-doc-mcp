import pytest

pytestmark = pytest.mark.anyio


async def test_prompts_reference_existing_tools(tools):
    names = {t.name for t in (await tools.client.list_tools()).tools}
    prompt = await tools.client.get_prompt("investigate_pixel", {"x": "5", "y": "7", "capture_path": "/tmp/a.rdc"})
    text = prompt.messages[0].content.text
    assert "pixel_history at (5, 7)" in text
    assert "Open /tmp/a.rdc" in text
    for tool in ("pixel_history", "debug_shader", "debug_variable_history", "edit_shader", "revert_shaders"):
        assert tool in names and tool in text
