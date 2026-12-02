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
| `list_actions` | Draws, dispatches, clears, copies and markers, filterable |
| `get_api_calls` | Recorded API calls and parameters for an action |
| `get_pipeline_state` | Shaders, vertex input, viewport, raster, depth/stencil, blend, targets |
| `get_shader` | Reflection, embedded source and disassembly |
| `get_shader_bindings` | Constant buffer values, resources and samplers per stage |
| `list_resources`, `get_resource_usage` | Resources and the events that use them |
| `view_texture` | Texture or bound target at an event, returned as an image |
| `save_texture` | Write a texture to png/jpg/bmp/tga/hdr/exr/dds |
| `texture_range`, `pick_pixel` | Value range and single texels |
| `pixel_history` | Every write to a pixel and why fragments failed |
| `get_buffer_data` | Hex or typed buffer contents |
| `get_mesh_data` | Decoded vertex inputs or post-transform outputs |
| `debug_shader` | Step a pixel, vertex or compute invocation |
| `get_debug_messages` | API validation and driver messages |
| `gpu_timings` | Slowest events by GPU duration |
| `execute_python` | Run Python against the replay for anything else |

Events are addressed by `event_id` from `list_actions`; tools default to the last
selected event. Resources are addressed by their integer id.
