"""MCP server exposing RenderDoc capture and replay analysis."""

import asyncio
import base64
import json
import os
import shlex
import shutil
import tempfile
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver import Image
from mcp.server.mcpserver.exceptions import ToolError

from .bridge import Worker, WorkerError

LATEST_RELEASE_URL = "https://api.github.com/repos/baldurk/renderdoc/releases/latest"

worker = Worker()

Target = int | Literal["depth"]


@asynccontextmanager
async def lifespan(_server):
    try:
        yield
    finally:
        await worker.stop()


mcp = MCPServer(
    "renderdoc",
    instructions=(
        "Inspect GPU frames with RenderDoc. Capture a program with capture_program or open an "
        ".rdc file with open_capture, browse the frame with list_actions, then inspect a draw's "
        "state, shaders, bindings, render targets and pixels by event_id. Tools that take an "
        "event_id default to the last selected event. Resource ids come from list_resources "
        "and from other tools' output."
    ),
    lifespan=lifespan,
)


async def call(method: str, timeout: float | None = None, **params: Any) -> dict[str, Any]:
    try:
        return await worker.call(method, timeout, **params)
    except WorkerError as exc:
        raise ToolError(str(exc)) from None


def fetch_latest_release() -> dict[str, Any]:
    request = urllib.request.Request(LATEST_RELEASE_URL, headers={"Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.lstrip("v").split(".") if part.isdigit())


@mcp.tool()
async def renderdoc_version() -> dict[str, Any]:
    """Report the installed RenderDoc version and compare it with the latest release on GitHub."""
    installed = await call("version")
    out: dict[str, Any] = {"installed": installed["version"], "commit": installed["commit"]}
    try:
        release = await asyncio.to_thread(fetch_latest_release)
    except OSError as exc:
        out["latest_error"] = str(exc)
        return out
    latest = release["tag_name"].lstrip("v")
    out.update(
        latest=latest,
        latest_published=release["published_at"],
        release_url=release["html_url"],
        up_to_date=version_key(installed["version"]) >= version_key(latest),
    )
    return out


@mcp.tool()
async def capture_program(
    executable: str,
    args: list[str] | None = None,
    working_dir: str | None = None,
    env: dict[str, str] | None = None,
    num_frames: int = 1,
    frame: int | None = None,
    delay_seconds: float = 3.0,
    timeout_seconds: float = 60.0,
    output: str | None = None,
    keep_running: bool = False,
    api_validation: bool = False,
    capture_callstacks: bool = False,
    ref_all_resources: bool = False,
    hook_children: bool = False,
    open_first: bool = True,
) -> dict[str, Any]:
    """Launch a program under RenderDoc and capture frames from it.

    By default the capture is triggered `delay_seconds` after the program starts
    rendering; pass `frame` to capture starting at a specific frame number instead.
    `output` is a path prefix for the .rdc files (RenderDoc appends the frame number);
    without it captures go to RenderDoc's temp directory. The program is terminated
    afterwards unless `keep_running` is set; the returned `ident` then works with
    capture_running_program. The first capture is opened for inspection unless
    `open_first` is false.
    """
    resolved = shutil.which(executable) or executable
    options = {
        "apiValidation": api_validation,
        "captureCallstacks": capture_callstacks,
        "refAllResources": ref_all_resources,
        "hookIntoChildren": hook_children,
    }
    result = await call(
        "capture",
        timeout=timeout_seconds + 30,
        executable=os.path.abspath(resolved),
        args=shlex.join(args or []),
        working_dir=os.path.abspath(working_dir) if working_dir else "",
        env=env or {},
        capture_template=os.path.abspath(os.path.expanduser(output)) if output else "",
        num_frames=num_frames,
        frame=frame,
        delay_seconds=delay_seconds,
        timeout_seconds=timeout_seconds,
        keep_running=keep_running,
        options=options,
    )
    return await finish_capture(result, open_first)


@mcp.tool()
async def list_capture_targets() -> dict[str, Any]:
    """List running programs that RenderDoc is injected into (launched by capture_program
    with keep_running, `renderdoccmd capture`, qrenderdoc, or the in-application API)."""
    return await call("list_capture_targets")


@mcp.tool()
async def capture_running_program(
    ident: int,
    num_frames: int = 1,
    frame: int | None = None,
    delay_seconds: float = 0.0,
    timeout_seconds: float = 30.0,
    force: bool = False,
    open_first: bool = True,
) -> dict[str, Any]:
    """Capture frames from a running program found by list_capture_targets. `force`
    takes the connection over from another client such as the RenderDoc UI."""
    result = await call(
        "capture_running",
        timeout=timeout_seconds + 30,
        ident=ident,
        num_frames=num_frames,
        frame=frame,
        delay_seconds=delay_seconds,
        timeout_seconds=timeout_seconds,
        force=force,
    )
    return await finish_capture(result, open_first)


async def finish_capture(result: dict[str, Any], open_first: bool) -> dict[str, Any]:
    if not result["captures"]:
        raise ToolError(
            f"no capture was made ({result['stopped']}, API: {result['api'] or 'none seen'})\n"
            f"{worker.log_tail(10)}"
        )
    if open_first:
        result["opened"] = await call("open_capture", path=result["captures"][0]["path"])
    return result


@mcp.tool()
async def open_capture(path: str) -> dict[str, Any]:
    """Open an .rdc capture for replay and return a summary of the frame."""
    return await call("open_capture", path=path)


@mcp.tool()
async def close_capture() -> dict[str, Any]:
    """Close the open capture and release its replay resources."""
    return await call("close_capture")


@mcp.tool(structured_output=False)
async def inspect_capture_file(path: str, thumbnail_size: int = 512) -> list[Any]:
    """Read an .rdc file's metadata and thumbnail without opening it for replay."""
    info = await call("inspect_capture_file", path=path, thumbnail_size=thumbnail_size)
    thumbnail = info.pop("thumbnail_png")
    if thumbnail is None:
        return [json.dumps(info)]
    return [json.dumps(info), Image(data=base64.b64decode(thumbnail), format="png")]


@mcp.tool()
async def export_capture(
    path: str, format: Literal["rdc", "xml", "zip.xml", "chrome.json"] | None = None
) -> dict[str, Any]:
    """Write the open capture in another format: xml (structured API calls without buffer
    data, easy to grep), zip.xml (xml plus buffers, re-importable), chrome.json (CPU
    timings for chrome://tracing) or rdc. The format defaults to the file extension."""
    return await call("export_capture", path=path, format=format)


@mcp.tool()
async def capture_summary() -> dict[str, Any]:
    """Summarise the open capture: API, GPU vendor, action counts and resource counts."""
    return await call("capture_summary")


@mcp.tool()
async def list_actions(
    start_event: int | None = None,
    end_event: int | None = None,
    name_filter: str | None = None,
    kinds: list[str] | None = None,
    max_depth: int | None = None,
    offset: int = 0,
    limit: int = 200,
) -> dict[str, Any]:
    """List the frame's actions (draws, dispatches, clears, copies, markers) in event order.

    `kinds` filters by RenderDoc ActionFlags names such as Drawcall, Dispatch, Clear,
    Copy, PushMarker or Indexed. `name_filter` is a case-insensitive substring match.
    Each row carries its enclosing debug markers.
    """
    return await call(
        "list_actions", start_event=start_event, end_event=end_event, name_filter=name_filter,
        kinds=kinds or [], max_depth=max_depth, offset=offset, limit=limit,
    )


@mcp.tool()
async def get_api_calls(event_id: int, max_depth: int = 6, max_items: int = 64) -> dict[str, Any]:
    """Show the API calls recorded for the action containing `event_id`, with their parameters."""
    return await call("get_api_calls", event_id=event_id, max_depth=max_depth, max_items=max_items)


@mcp.tool()
async def get_pipeline_state(event_id: int | None = None) -> dict[str, Any]:
    """Describe the pipeline at an event: shaders, vertex input, viewport, raster,
    depth/stencil, blending and bound render targets."""
    return await call("get_pipeline_state", event_id=event_id)


@mcp.tool()
async def get_shader(
    stage: str = "pixel",
    event_id: int | None = None,
    disassembly_target: str | None = None,
    include_disassembly: bool = True,
    include_source: bool = True,
) -> dict[str, Any]:
    """Reflect the shader bound to `stage` (vertex, pixel, compute, geometry, hull, domain,
    task, mesh) at an event. Includes embedded debug source when the capture has it and
    disassembly in `disassembly_target` (the first available target by default)."""
    return await call(
        "get_shader", event_id=event_id, stage=stage, disassembly_target=disassembly_target,
        include_disassembly=include_disassembly, include_source=include_source,
    )


@mcp.tool()
async def get_shader_bindings(
    stage: str = "pixel",
    event_id: int | None = None,
    include_contents: bool = True,
    only_used: bool = True,
) -> dict[str, Any]:
    """List what is bound to a shader stage at an event: constant buffers with their
    decoded variable values, read-only and read-write resources, and samplers."""
    return await call(
        "get_shader_bindings", event_id=event_id, stage=stage,
        include_contents=include_contents, only_used=only_used,
    )


@mcp.tool()
async def edit_shader(
    source: str,
    stage: str = "pixel",
    event_id: int | None = None,
    entry_point: str = "main",
    encoding: str | None = None,
) -> dict[str, Any]:
    """Compile new source for the shader bound to `stage` at an event and use it in place
    of the captured shader everywhere in the frame, so its effect shows up in view_texture,
    pick_pixel, pixel_history and debug_shader.

    `encoding` is GLSL or HLSL (or another encoding the API accepts); by default the
    captured shader's own language is used when it is textual, otherwise the first
    accepted one (GLSL for Vulkan). Keep the original interface: same inputs, outputs and
    bindings. Editing the same shader again replaces the previous edit.
    """
    return await call("edit_shader", source=source, stage=stage, event_id=event_id,
                      entry_point=entry_point, encoding=encoding)


@mcp.tool()
async def revert_shaders(shader_id: int | None = None) -> dict[str, Any]:
    """Undo edit_shader for one shader (original or edited id), or for every edited shader."""
    return await call("revert_shaders", shader_id=shader_id)


@mcp.tool()
async def list_resources(
    kind: str | None = None, name_filter: str | None = None, offset: int = 0, limit: int = 200
) -> dict[str, Any]:
    """List resources in the capture. `kind` is a RenderDoc ResourceType such as Texture,
    Buffer, Shader, PipelineState, RenderPass or Sampler."""
    return await call("list_resources", kind=kind, name_filter=name_filter, offset=offset, limit=limit)


@mcp.tool()
async def get_resource_usage(resource_id: int) -> dict[str, Any]:
    """List every event that reads or writes a resource, and how."""
    return await call("get_resource_usage", resource_id=resource_id)


@mcp.tool()
async def get_resource(resource_id: int, max_creation_calls: int = 8) -> dict[str, Any]:
    """Describe one resource: type, size and format, related resources (e.g. a view's
    image, an image's memory), the API calls that created it and how many events use it."""
    return await call("get_resource", resource_id=resource_id, max_creation_calls=max_creation_calls)


@mcp.tool(structured_output=False)
async def view_texture(
    resource_id: int | None = None,
    event_id: int | None = None,
    target: Target = 0,
    mip: int = 0,
    slice: int = 0,
    sample: int = 0,
    black_point: float | None = None,
    white_point: float | None = None,
) -> list[Any]:
    """Render a texture as it is at an event and return it as a PNG image.

    Without `resource_id` the color target `target` (or "depth") bound at the event is
    shown. Use `black_point`/`white_point` to remap the visible range, e.g. for depth or
    HDR data; texture_range reports the actual range.
    """
    with tempfile.TemporaryDirectory(prefix="renderdoc-mcp-") as tmp:
        path = os.path.join(tmp, "texture.png")
        info = await call(
            "save_texture", path=path, resource_id=resource_id, event_id=event_id, target=target,
            mip=mip, slice=slice, sample=sample, alpha="checkerboard",
            black_point=black_point, white_point=white_point,
        )
        image = Image(data=await asyncio.to_thread(Path(path).read_bytes), format="png")
    del info["path"]
    return [json.dumps(info), image]


@mcp.tool()
async def save_texture(
    path: str,
    resource_id: int | None = None,
    event_id: int | None = None,
    target: Target = 0,
    mip: int = 0,
    slice: int = 0,
    sample: int = 0,
    alpha: Literal["preserve", "discard", "checkerboard"] = "preserve",
    black_point: float | None = None,
    white_point: float | None = None,
) -> dict[str, Any]:
    """Save a texture as it is at an event. The file type follows the extension of `path`:
    png, jpg, bmp, tga, hdr, exr or dds (dds keeps every mip and slice)."""
    return await call(
        "save_texture", path=path, resource_id=resource_id, event_id=event_id, target=target,
        mip=mip, slice=slice, sample=sample, alpha=alpha,
        black_point=black_point, white_point=white_point,
    )


@mcp.tool()
async def texture_range(
    resource_id: int | None = None,
    event_id: int | None = None,
    target: Target = 0,
    mip: int = 0,
    slice: int = 0,
    sample: int = 0,
) -> dict[str, Any]:
    """Report the per-channel minimum and maximum values of a texture at an event."""
    return await call(
        "texture_range", resource_id=resource_id, event_id=event_id, target=target,
        mip=mip, slice=slice, sample=sample,
    )


@mcp.tool()
async def texture_histogram(
    resource_id: int | None = None,
    event_id: int | None = None,
    target: Target = 0,
    mip: int = 0,
    slice: int = 0,
    sample: int = 0,
    channels: str = "rgb",
    buckets: int = 16,
    min_value: float | None = None,
    max_value: float | None = None,
) -> dict[str, Any]:
    """Count texel values of the selected channels into buckets across a range (the
    texture's own min/max by default). `buckets` must divide 256."""
    return await call(
        "texture_histogram", resource_id=resource_id, event_id=event_id, target=target, mip=mip,
        slice=slice, sample=sample, channels=channels, buckets=buckets, min_value=min_value,
        max_value=max_value,
    )


@mcp.tool()
async def pick_pixel(
    x: int,
    y: int,
    resource_id: int | None = None,
    event_id: int | None = None,
    target: Target = 0,
    mip: int = 0,
    slice: int = 0,
    sample: int = 0,
) -> dict[str, Any]:
    """Read one texel of a texture (or of the bound color/depth target) at an event."""
    return await call(
        "pick_pixel", x=x, y=y, resource_id=resource_id, event_id=event_id, target=target,
        mip=mip, slice=slice, sample=sample,
    )


@mcp.tool()
async def pixel_history(
    x: int,
    y: int,
    resource_id: int | None = None,
    event_id: int | None = None,
    target: Target = 0,
    mip: int = 0,
    slice: int = 0,
    sample: int = 0,
) -> dict[str, Any]:
    """List every event up to `event_id` that touched a pixel, with the value before and
    after, the shader output, and why fragments were rejected (depth, stencil, culling...)."""
    return await call(
        "pixel_history", x=x, y=y, resource_id=resource_id, event_id=event_id, target=target,
        mip=mip, slice=slice, sample=sample,
    )


@mcp.tool()
async def get_buffer_data(
    resource_id: int,
    offset: int = 0,
    length: int = 256,
    format: Literal["hex", "float32", "float16", "float64", "uint8", "int8", "uint16", "int16",
                    "uint32", "int32", "uint64", "int64"] = "hex",
    stride: int | None = None,
) -> dict[str, Any]:
    """Read bytes from a buffer as a hex dump or as typed values, optionally grouped into
    rows of `stride` bytes. Contents reflect the currently selected event."""
    return await call(
        "get_buffer_data", resource_id=resource_id, offset=offset, length=length,
        format=format, stride=stride,
    )


@mcp.tool()
async def get_mesh_data(
    event_id: int | None = None,
    stage: Literal["vs_in", "vs_out", "gs_out"] = "vs_in",
    start: int = 0,
    count: int = 32,
    instance: int = 0,
) -> dict[str, Any]:
    """Decode vertices of a draw: vertex shader inputs, or post-transform outputs of the
    vertex or geometry/tessellation stage."""
    return await call("get_mesh_data", event_id=event_id, stage=stage, start=start, count=count,
                      instance=instance)


@mcp.tool()
async def debug_shader(
    mode: Literal["pixel", "vertex", "compute"],
    event_id: int | None = None,
    x: int | None = None,
    y: int | None = None,
    sample: int | None = None,
    primitive: int | None = None,
    vertex: int | None = None,
    instance: int = 0,
    view: int = 0,
    group: list[int] | None = None,
    thread: list[int] | None = None,
) -> dict[str, Any]:
    """Run a shader invocation to completion and summarise it: inputs, final outputs,
    locals at the end, and the steps that produced NaN/Inf or sampled textures.

    pixel: needs x, y (optionally sample and primitive). vertex: needs the vertex number
    within the draw. compute: needs group and thread as [x, y, z].

    The trace is kept until the next debug_shader call: walk it with debug_steps,
    inspect any point with debug_variables, and follow one value with
    debug_variable_history. Steps map to source lines when the shader has debug info
    and to disassembly lines otherwise.
    """
    return await call(
        "debug_shader", mode=mode, event_id=event_id, x=x, y=y, sample=sample, primitive=primitive,
        vertex=vertex, instance=instance, view=view, group=group, thread=thread,
    )


@mcp.tool()
async def debug_steps(
    start: int = 1,
    count: int = 50,
    line: int | None = None,
    disassembly_line: int | None = None,
    watch: list[str] | None = None,
    events_only: bool = False,
) -> dict[str, Any]:
    """List steps of the current shader trace: the instruction executed (source line and
    disassembly), the registers it changed and the source variables they belong to.

    Filters: `line` / `disassembly_line` act like breakpoints, `watch` keeps only changes
    to the named source variables or registers, `events_only` keeps steps that produced
    NaN/Inf, sampled a texture or hit a debug break. Continue from `next_start`.
    Step 0 is the initial state.
    """
    return await call(
        "debug_steps", start=start, count=count, line=line, disassembly_line=disassembly_line,
        watch=watch or [], events_only=events_only,
    )


@mcp.tool()
async def debug_variables(
    step: int | None = None, names: list[str] | None = None, include_registers: bool = False
) -> dict[str, Any]:
    """Show every source variable in scope at a step of the current shader trace (the last
    step by default), with the next instruction and call stack. Raw registers are included
    when asked for or when the shader has no variable names."""
    return await call("debug_variables", step=step, names=names or [], include_registers=include_registers)


@mcp.tool()
async def debug_variable_history(name: str, start: int = 0, limit: int = 100) -> dict[str, Any]:
    """Follow one source variable or register through the current shader trace, listing
    each step that changed it with the instruction responsible and the new value."""
    return await call("debug_variable_history", name=name, start=start, limit=limit)


@mcp.tool()
async def get_debug_messages(
    min_severity: Literal["high", "medium", "low", "info"] = "info", limit: int = 200
) -> dict[str, Any]:
    """List API validation and driver messages recorded in or generated by the capture."""
    return await call("get_debug_messages", min_severity=min_severity, limit=limit)


@mcp.tool()
async def gpu_timings(top: int = 30) -> dict[str, Any]:
    """Measure GPU time per event by replaying the frame, returning the slowest events."""
    return await call("gpu_timings", top=top)


@mcp.tool()
async def list_counters(name_filter: str | None = None) -> dict[str, Any]:
    """List the GPU counters the replay device offers: generic ones such as
    "GPU Duration", "Samples Passed" or "PS Invocations", plus vendor counters."""
    return await call("list_counters", name_filter=name_filter)


@mcp.tool()
async def fetch_counters(
    names: list[str],
    start_event: int | None = None,
    end_event: int | None = None,
    sort_by: str | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    """Measure the named counters for every event by replaying the frame, optionally
    limited to an event range and sorted (descending) by one counter."""
    return await call("fetch_counters", names=names, start_event=start_event, end_event=end_event,
                      sort_by=sort_by, limit=limit)


@mcp.tool()
async def execute_python(code: str) -> dict[str, Any]:
    """Run Python inside the replay process for anything the other tools do not cover.

    In scope: `rd` (the renderdoc module), `controller` (ReplayController), `capture`
    (CaptureFile), `sdfile` (structured API data) and `resource(id)` mapping an integer
    id to a ResourceId. Printed output is returned, along with whatever is assigned to
    `result`.
    """
    return await call("execute_python", code=code)


def capture_step(capture_path: str) -> str:
    if capture_path:
        return f"Open {capture_path} with open_capture."
    return "Use the capture that is already open (capture_summary), or ask which .rdc to open."


@mcp.prompt()
def investigate_pixel(x: str, y: str, capture_path: str = "", expected: str = "") -> str:
    """Find out why a pixel ends up with its final value."""
    expectation = f" It should look like: {expected}." if expected else ""
    return f"""Investigate pixel ({x}, {y}) in a RenderDoc capture.{expectation}

1. {capture_step(capture_path)}
2. Find the last action that writes the frame's final color target (list_actions with
   kinds ["Drawcall", "Dispatch", "Clear", "Copy"]), then run pixel_history at ({x}, {y}).
3. For the event that produced the wrong value, check why fragments passed or were rejected,
   then get_pipeline_state and get_shader_bindings for its pixel shader.
4. debug_shader in pixel mode at ({x}, {y}) for that event (pass the primitive from
   pixel_history when several fragments land there). Look at outputs and nan_or_inf_steps,
   follow suspicious values back with debug_variable_history, and use debug_steps and
   debug_variables around the step where a value first goes wrong.
5. If a fix is clear, try it with edit_shader and confirm with pick_pixel or view_texture,
   then revert_shaders.

Report the event, the shader line or instruction responsible, and the evidence."""


@mcp.prompt()
def profile_frame(capture_path: str = "") -> str:
    """Find where a frame spends its GPU time."""
    return f"""Profile the GPU cost of a frame in a RenderDoc capture.

1. {capture_step(capture_path)}
2. Run gpu_timings to find the most expensive events, and list_actions to see which
   debug markers (passes) they belong to.
3. For the top events, fetch_counters with whatever list_counters offers among
   "Samples Passed", "PS Invocations", "VS Invocations" and "CS Invocations" to tell
   overdraw, heavy shading and geometry cost apart.
4. Inspect the worst offenders with get_pipeline_state, get_shader and view_texture.

Report the costliest passes and draws with their timings and the likely reason for each."""


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
