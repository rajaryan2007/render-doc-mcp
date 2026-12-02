import asyncio
import os
import signal

import pytest

pytestmark = pytest.mark.anyio


async def test_capture_program_records_and_opens(capture):
    assert capture["stopped"] == "captured"
    assert capture["api"] == "Vulkan"
    assert len(capture["captures"]) == 1
    assert capture["opened"]["path"] == capture["captures"][0]["path"]


async def test_capture_running_program(tools, vkcube, tmp_path):
    existing = {t["pid"] for t in (await tools("list_capture_targets"))["targets"]}
    # renderdoccmd returns once the program is launched with RenderDoc injected; its exit
    # status is not an error code here.
    launcher = await asyncio.create_subprocess_exec(
        "renderdoccmd", "capture", "-c", str(tmp_path / "attached"), *vkcube,
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
    await launcher.wait()
    target = None
    for _ in range(50):
        targets = (await tools("list_capture_targets"))["targets"]
        target = next((t for t in targets if t["pid"] not in existing and t["api"]), None)
        if target:
            break
        await asyncio.sleep(0.1)
    assert target is not None, "vkcube never showed up as a capture target"
    try:
        result = await tools("capture_running_program", ident=target["ident"], open_first=False)
    finally:
        os.kill(target["pid"], signal.SIGTERM)
    assert result["stopped"] == "captured"
    assert os.path.dirname(result["captures"][0]["path"]) == str(tmp_path)
