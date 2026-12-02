# renderdoc-mcp

MCP server for [RenderDoc](https://renderdoc.org): capture frames from a program,
then inspect draws, pipeline state, shaders, bindings, textures, buffers, meshes and
pixels from an MCP client.

Targets RenderDoc 1.46 and 1.47 (1.47 made no Python API changes).

## How it works

The `renderdoc` Python module is only shipped embedded in `qrenderdoc`, so the
server starts `qrenderdoc --python worker.py` headless (`QT_QPA_PLATFORM=offscreen`)
and talks to it over a Unix socket. The worker keeps the capture open between
calls. If replay crashes the process, the next call starts a new worker and
reopens the capture.

## Requirements

- Linux with RenderDoc installed (`qrenderdoc` on `PATH`, or set `RENDERDOC_QRENDERDOC`)
- [uv](https://docs.astral.sh/uv/)
- For `capture_program`: the program must render through X11 (xlib/xcb), since
  RenderDoc on Linux does not hook Wayland surfaces, and the server needs `DISPLAY`
  in its environment.

## Setup

```sh
uv sync
```

Claude Code:

```sh
claude mcp add renderdoc -- uv run --project /path/to/render-doc-mpc renderdoc-mcp
```

Other clients:

```json
{
  "mcpServers": {
    "renderdoc": {
      "command": "uv",
      "args": ["run", "--project", "/path/to/render-doc-mpc", "renderdoc-mcp"]
    }
  }
}
```

## Tools

| Tool | Purpose |
| --- | --- |
| `renderdoc_version` | Installed version vs. latest GitHub release |
| `capture_program` | Launch a program, capture frames, open the first one |
| `list_capture_targets`, `capture_running_program` | Capture from programs already running with RenderDoc injected |
| `open_capture`, `close_capture`, `capture_summary` | Capture lifetime and overview |
| `inspect_capture_file` | Metadata and thumbnail of an .rdc without replaying it |
| `export_capture` | Convert the open capture to xml, zip.xml, chrome.json or rdc |
| `list_actions` | Draws, dispatches, clears, copies and markers, filterable |
| `get_api_calls` | Recorded API calls and parameters for an action |
| `get_pipeline_state` | Shaders, vertex input, viewport, raster, depth/stencil, blend, targets |
| `get_shader` | Reflection, embedded source and disassembly |
| `get_shader_bindings` | Constant buffer values, resources and samplers per stage |
| `edit_shader`, `revert_shaders` | Replace a shader with new GLSL/HLSL for the whole frame, and undo it |
| `list_resources`, `get_resource_usage` | Resources and the events that use them |
| `get_resource` | One resource with related resources and the calls that created it |
| `view_texture` | Texture or bound target at an event, returned as an image |
| `save_texture` | Write a texture to png/jpg/bmp/tga/hdr/exr/dds |
| `texture_range`, `texture_histogram`, `pick_pixel` | Value range, distribution and single texels |
| `pixel_history` | Every write to a pixel and why fragments failed |
| `get_buffer_data` | Hex or typed buffer contents |
| `get_mesh_data` | Decoded vertex inputs or post-transform outputs |
| `debug_shader` | Run a pixel, vertex or compute invocation and summarise inputs, outputs and locals |
| `debug_steps` | Walk the trace with source/disassembly lines; break on a line, watch variables |
| `debug_variables` | Every source variable in scope at a step |
| `debug_variable_history` | Each change to one variable and the instruction that made it |
| `get_debug_messages` | API validation and driver messages |
| `gpu_timings` | Slowest events by GPU duration |
| `list_counters`, `fetch_counters` | Any GPU counter per event, sortable |
| `execute_python` | Run Python against the replay for anything else |

Events are addressed by `event_id` from `list_actions`; tools default to the last
selected event. Resources are addressed by their integer id.

## Prompts

- `investigate_pixel(x, y, capture_path?, expected?)`: pixel history, then shader
  debugging and an optional `edit_shader` fix for one pixel.
- `profile_frame(capture_path?)`: GPU timings and counters for the costliest passes.

## Shader debugging

`debug_shader` runs the whole invocation once and keeps the trace, so the other
`debug_*` tools can move back and forth through it without replaying:

1. `debug_shader(mode="pixel", event_id=..., x=..., y=...)` reports the inputs, the
   final outputs, locals at the end, and any steps that produced NaN or Inf.
2. `debug_variable_history(name="normal")` shows where a value went wrong.
3. `debug_steps(start=..., watch=["normal"])` or `debug_steps(line=42)` shows the
   instructions around it; `debug_variables(step=...)` shows everything in scope there.

Steps map to source lines when the shader was compiled with debug info, and to
lines of the `get_shader` disassembly otherwise. Variable names come from the
shader's debug info or SPIR-V names; registers are available either way.

## Development

```sh
uv run pytest
```

The tests capture `vkcube --wsi xcb`, so they need RenderDoc, `vkcube`, a Vulkan GPU and
an X11 display (XWayland works); without them they are skipped.
