import base64
import json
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
    assert shader["outputs"][0]["builtin"] == "Position"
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
    from_memory = [column[r] for r in range(4) for column in columns]
    assert from_memory == pytest.approx([value for row in mvp for value in row])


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
    assert mesh["attributes"][0]["name"] == "gl_Position"
    assert all(len(v["gl_Position"]) == 4 for v in mesh["vertices"])


async def test_debugged_pixel_output_matches_rendered_pixel(tools, draw):
    state = await tools("get_pipeline_state", event_id=draw["event_id"])
    x, y = viewport_center(state)
    trace = await tools("debug_shader", mode="pixel", event_id=draw["event_id"], x=x, y=y)
    assert trace["stage"] == "Pixel"
    assert trace["nan_or_inf_steps"] == []
    output = next(o for o in trace["outputs"] if o["name"] == "uFragColor")
    pixel = await tools("pick_pixel", event_id=draw["event_id"], x=x, y=y)
    assert output["value"] == pytest.approx(pixel["value"], abs=1 / 255 + 1e-6)


async def test_debug_steps_locate_output_write(tools, draw):
    state = await tools("get_pipeline_state", event_id=draw["event_id"])
    x, y = viewport_center(state)
    await tools("debug_shader", mode="pixel", event_id=draw["event_id"], x=x, y=y)
    steps = await tools("debug_steps", watch=["uFragColor"])
    write = steps["steps"][-1]
    assert "uFragColor" in write["disassembly"]
    assert write["changes"][0]["source"] == ["uFragColor"]


async def test_debug_variable_history_agrees_with_variables(tools, draw):
    state = await tools("get_pipeline_state", event_id=draw["event_id"])
    x, y = viewport_center(state)
    await tools("debug_shader", mode="pixel", event_id=draw["event_id"], x=x, y=y)
    first = (await tools("debug_variable_history", name="normal"))["changes"][0]
    at_step = await tools("debug_variables", step=first["step"], names=["normal"])
    assert at_step["variables"][0]["value"] == pytest.approx(first["value"])
    with pytest.raises(ToolFailed, match="neither a source variable nor a register"):
        await tools("debug_variable_history", name="no_such_variable")


async def test_debugged_vertex_matches_post_transform_data(tools, draw):
    trace = await tools("debug_shader", mode="vertex", event_id=draw["event_id"], vertex=5)
    position = next(o for o in trace["outputs"] if o["name"] == "gl_Position")["value"]
    mesh = await tools("get_mesh_data", event_id=draw["event_id"], stage="vs_out", start=5, count=1)
    assert position == pytest.approx(mesh["vertices"][0]["gl_Position"])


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


SOLID_RED = """#version 450
layout(location = 0) in vec4 texcoord;
layout(location = 1) in vec3 frag_pos;
layout(location = 0) out vec4 uFragColor;
void main() { uFragColor = vec4(1.0, 0.0, 0.0, 1.0); }
"""


async def test_edited_shader_renders_until_reverted(tools, draw):
    state = await tools("get_pipeline_state", event_id=draw["event_id"])
    x, y = viewport_center(state)
    original = await tools("pick_pixel", event_id=draw["event_id"], x=x, y=y)

    edit = await tools("edit_shader", source=SOLID_RED, event_id=draw["event_id"], stage="pixel")
    assert edit["encoding"] == "GLSL"
    edited = await tools("pick_pixel", event_id=draw["event_id"], x=x, y=y)
    assert edited["value"] == pytest.approx([1.0, 0.0, 0.0, 1.0])
    trace = await tools("debug_shader", mode="pixel", event_id=draw["event_id"], x=x, y=y)
    assert trace["shader"] == edit["replacement"]
    assert (await tools("capture_summary"))["edited_shaders"] == [edit["original"]]

    reverted = await tools("revert_shaders")
    assert reverted["reverted"] == [edit["original"]]
    restored = await tools("pick_pixel", event_id=draw["event_id"], x=x, y=y)
    assert restored["value"] == pytest.approx(original["value"])


async def test_edit_shader_reports_compile_errors(tools, draw):
    with pytest.raises(ToolFailed, match="failed to compile"):
        await tools("edit_shader", source="#version 450\nvoid main() { nope; }", event_id=draw["event_id"])


async def test_counters_measure_the_draw(tools, draw):
    names = [c["name"] for c in (await tools("list_counters"))["counters"]]
    assert "Input Vertices Read" in names
    counters = await tools("fetch_counters", names=["Input Vertices Read", "Samples Passed"])
    row = next(e for e in counters["events"] if e["event_id"] == draw["event_id"])
    assert row["Input Vertices Read"] == draw["num_indices"]
    assert row["Samples Passed"] > 0
    with pytest.raises(ToolFailed, match="unknown counters"):
        await tools("fetch_counters", names=["No Such Counter"])


async def test_resource_details_include_creation(tools, draw):
    bindings = await tools("get_shader_bindings", event_id=draw["event_id"], stage="pixel")
    texture = await tools("get_resource", resource_id=bindings["read_only_resources"][0]["resource"]["id"])
    assert texture["type"] == "Texture"
    assert texture["creation_calls"][0]["function"] == "vkCreateImage"
    assert texture["creation_calls"][0]["params"]["CreateInfo"]["format"] == "VK_FORMAT_R8G8B8A8_SRGB"
    assert texture["events_using"] >= 1


async def test_histogram_counts_every_texel(tools, draw):
    histogram = await tools("texture_histogram", event_id=draw["event_id"], channels="rgb", buckets=8)
    width, height, _ = (await tools("get_pipeline_state", event_id=draw["event_id"]))["color_targets"][0]["size"]
    assert len(histogram["buckets"]) == 8
    assert sum(b["count"] for b in histogram["buckets"]) == width * height * 3


async def test_inspect_capture_file_without_replay(tools, capture):
    result = await tools.raw("inspect_capture_file", path=capture["captures"][0]["path"], thumbnail_size=128)
    info = json.loads(result.content[0].text)
    assert info["api"] == "Vulkan"
    assert info["local_replay"] == "Supported"
    png = base64.b64decode(next(c for c in result.content if c.type == "image").data)
    assert max(struct.unpack(">II", png[16:24])) == 128


async def test_export_xml(tools, opened, tmp_path):
    exported = await tools("export_capture", path=str(tmp_path / "frame.xml"))
    assert exported["format"] == "xml"
    text = (tmp_path / "frame.xml").read_text()
    assert text.startswith("<?xml")
    assert "vkCmdDraw" in text

