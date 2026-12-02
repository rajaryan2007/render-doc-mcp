import base64
import struct

import pytest

from conftest import ToolFailed

pytestmark = pytest.mark.anyio

CLEAR = [0.2, 0.2, 0.2, 0.2]


def viewport_center(pipeline):
    vp = pipeline["viewport"]
    return int(vp["x"] + vp["width"] / 2), int(vp["y"] + vp["height"] / 2)


async def test_summary_describes_frame(opened):
    assert opened["api"] == "Vulkan"
    assert opened["action_counts"]["Drawcall"] == 1
    assert opened["action_counts"]["Present"] == 1


async def test_api_calls_include_bound_pipeline(tools, draw):
    calls = await tools("get_api_calls", event_id=draw["event_id"])
    functions = [c["function"] for c in calls["calls"]]
    assert functions[-1] == "vkCmdDraw"
    assert "vkCmdBindPipeline" in functions


async def test_pipeline_state(tools, draw):
    state = await tools("get_pipeline_state", event_id=draw["event_id"])
    assert set(state["shaders"]) == {"Vertex", "Pixel"}
    assert state["topology"] == "TriangleList"
    assert state["depth"]["test"] and state["depth"]["function"] == "LessEqual"
    assert state["color_targets"][0]["format"] == "B8G8R8A8_UNORM"
    assert state["depth_target"]["format"] == "D16"


async def test_shader_reflection_and_disassembly(tools, draw):
    shader = await tools("get_shader", event_id=draw["event_id"], stage="vs")
    assert [o["builtin"] for o in shader["outputs"]][0] == "Position"
    assert shader["constant_blocks"][0]["name"] == "ubuf"
    assert "OpEntryPoint" in shader["disassembly"] or "main" in shader["disassembly"]


async def test_constant_buffer_contents_match_buffer_bytes(tools, draw):
    bindings = await tools("get_shader_bindings", event_id=draw["event_id"], stage="vertex")
    block = bindings["constant_blocks"][0]
    mvp = next(v for v in block["variables"] if v["name"] == "MVP")["value"]
    raw = await tools("get_buffer_data", resource_id=block["buffer"]["id"], offset=block["offset"],
                      length=64, format="float32")
    # std140 mat4 is column-major in memory; reflection reports rows.
    columns = [raw["values"][i:i + 4] for i in range(0, 16, 4)]
    rows = [[column[r] for column in columns] for r in range(4)]
    assert sum(rows, []) == pytest.approx(sum(mvp, []))


async def test_pixel_shader_samples_texture(tools, draw):
    bindings = await tools("get_shader_bindings", event_id=draw["event_id"], stage="pixel")
    texture = bindings["read_only_resources"][0]
    assert texture["name"] == "tex"
    assert texture["format"] == "R8G8B8A8_SRGB"


async def test_view_texture_returns_png_of_target_size(tools, draw):
    result = await tools.raw("view_texture", event_id=draw["event_id"])
    image = next(c for c in result.content if c.type == "image")
    png = base64.b64decode(image.data)
    width, height = struct.unpack(">II", png[16:24])
    state = await tools("get_pipeline_state", event_id=draw["event_id"])
    assert [width, height] == state["color_targets"][0]["size"][:2]


async def test_save_texture_writes_requested_format(tools, draw, tmp_path):
    path = tmp_path / "depth.exr"
    saved = await tools("save_texture", path=str(path), event_id=draw["event_id"], target="depth")
    assert saved["format"] == "D16"
    assert path.read_bytes()[:4] == b"\x76\x2f\x31\x01"


async def test_pixel_values_and_history(tools, draw):
    state = await tools("get_pipeline_state", event_id=draw["event_id"])
    x, y = viewport_center(state)

    corner = await tools("pick_pixel", event_id=draw["event_id"], x=1, y=1)
    assert corner["value"] == pytest.approx(CLEAR, abs=1e-3)

    history = await tools("pixel_history", event_id=draw["event_id"], x=x, y=y)
    events = [h["event_id"] for h in history["history"]]
    assert draw["event_id"] in events
    assert any(h["passed"] for h in history["history"] if h["event_id"] == draw["event_id"])


async def test_mesh_outputs(tools, draw):
    mesh = await tools("get_mesh_data", event_id=draw["event_id"], stage="vs_out", count=3)
    assert mesh["num_indices"] == 36
    assert [a["name"] for a in mesh["attributes"]][0] == "gl_Position"
    assert all(len(v["gl_Position"]) == 4 for v in mesh["vertices"])


async def test_debug_pixel_shader(tools, draw):
    state = await tools("get_pipeline_state", event_id=draw["event_id"])
    x, y = viewport_center(state)
    trace = await tools("debug_shader", mode="pixel", event_id=draw["event_id"], x=x, y=y, max_steps=5)
    assert trace["stage"] == "Pixel"
    assert trace["total_steps"] > 0
    assert len(trace["steps"]) == 5


async def test_resource_usage(tools, draw):
    usage = await tools("get_resource_usage", resource_id=draw["outputs"][0]["id"])
    assert {"event_id": draw["event_id"], "usage": "ColorTarget"} in usage["usage"]


async def test_execute_python(tools, opened):
    out = await tools("execute_python", code="print('hi'); result = len(controller.GetTextures())")
    assert out["stdout"] == "hi\n"
    assert out["result"] == opened["textures"]


async def test_invalid_arguments_are_reported(tools, opened):
    with pytest.raises(ToolFailed, match="unknown shader stage 'bogus'"):
        await tools("get_shader", stage="bogus")
    with pytest.raises(ToolFailed, match="unknown resource id"):
        await tools("get_resource_usage", resource_id=999999999)


async def test_worker_crash_reopens_capture(tools, opened):
    with pytest.raises(ToolFailed, match="qrenderdoc exited"):
        await tools("execute_python", code="import os; os._exit(1)")
    summary = await tools("capture_summary")
    assert summary["path"] == opened["path"]
