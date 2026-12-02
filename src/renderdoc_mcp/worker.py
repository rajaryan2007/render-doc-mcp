"""Replay worker run inside `qrenderdoc --python`.

The `renderdoc` module only ships embedded in qrenderdoc, so the server starts
qrenderdoc headless with this script. It connects back over a Unix socket and
answers newline-delimited JSON requests until the socket closes.
"""

import base64
import contextlib
import io
import json
import os
import re
import signal
import socket
import struct
import sys
import time
import traceback

import renderdoc as rd

HANDLERS = {}


def rpc(fn):
    HANDLERS[fn.__name__] = fn
    return fn


class RequestError(Exception):
    pass


def ename(value):
    return getattr(value, "name", None) or str(value)


def parse_enum(enum_type, name, what):
    for member in enum_type:
        if member.name.lower() == str(name).lower():
            return member
    choices = ", ".join(m.name for m in enum_type if m.name != "Count")
    raise RequestError(f"unknown {what} '{name}', expected one of: {choices}")


STAGE_ALIASES = {
    "vs": "Vertex", "vertex": "Vertex",
    "hs": "Hull", "tcs": "Hull", "hull": "Hull",
    "ds": "Domain", "tes": "Domain", "domain": "Domain",
    "gs": "Geometry", "geometry": "Geometry",
    "ps": "Pixel", "fs": "Pixel", "fragment": "Pixel", "pixel": "Pixel",
    "cs": "Compute", "compute": "Compute",
    "ts": "Task", "as": "Task", "task": "Task",
    "ms": "Mesh", "mesh": "Mesh",
}
SHADER_STAGES = ("Task", "Mesh", "Vertex", "Hull", "Domain", "Geometry", "Pixel", "Compute")


def parse_stage(name):
    return parse_enum(rd.ShaderStage, STAGE_ALIASES.get(str(name).lower(), name), "shader stage")


# ShaderValue member holding each VarType.
VALUE_FIELDS = {
    "Float": "f32v", "Double": "f64v", "Half": "f16v", "Bool": "u32v",
    "SInt": "s32v", "UInt": "u32v", "SShort": "s16v", "UShort": "u16v",
    "SLong": "s64v", "ULong": "u64v", "SByte": "s8v", "UByte": "u8v",
}


def var_to_json(var, depth=0):
    out = {"name": var.name, "type": ename(var.type)}
    if var.members:
        if depth < 8:
            out["members"] = [var_to_json(m, depth + 1) for m in var.members]
        else:
            out["members"] = f"<{len(var.members)} members>"
        return out
    field = VALUE_FIELDS.get(ename(var.type))
    if field is None:
        return out
    rows, cols = max(var.rows, 1), max(var.columns, 1)
    values = list(getattr(var.value, field)[:rows * cols])
    if rows > 1:
        out["value"] = [values[r * cols:(r + 1) * cols] for r in range(rows)]
    else:
        out["value"] = values[0] if cols == 1 else values
    return out


def pixel_json(value, fmt):
    comp = ename(fmt.compType)
    if comp == "UInt":
        return list(value.uintValue)
    if comp == "SInt":
        return list(value.intValue)
    return list(value.floatValue)


def unpack_element(fmt, data, offset):
    """Decode one vertex element, following RenderDoc's decode_mesh example."""
    if fmt.Special():
        return f"<packed {fmt.Name()}>"
    if offset + fmt.ElementSize() > len(data):
        return None
    comp = ename(fmt.compType)
    base = {"UNorm": "UInt", "UScaled": "UInt", "SNorm": "SInt", "SScaled": "SInt"}.get(comp, comp)
    codes = {"UInt": "xBHxIxxxQ", "SInt": "xbhxixxxq"}.get(base, "xxexfxxxd")
    values = struct.unpack_from(f"<{fmt.compCount}{codes[fmt.compByteWidth]}", data, offset)
    bits = fmt.compByteWidth * 8
    if comp == "UNorm":
        values = [v / ((1 << bits) - 1) for v in values]
    elif comp == "SNorm":
        values = [max(v / ((1 << (bits - 1)) - 1), -1.0) for v in values]
    values = list(values)
    if fmt.BGRAOrder():
        values = [values[i] for i in (2, 1, 0, 3)]
    return values


class Replay:
    def __init__(self):
        self.cap = None
        self.controller = None
        self.path = None
        self.reset()

    def reset(self):
        self.sdfile = None
        self.actions = []  # (action, depth, enclosing marker names) in event order
        self.by_event = {}
        self.ids = {}
        self.names = {}
        self.resources = {}
        self.textures = {}
        self.buffers = {}
        self.event = None
        self.debug = None
        self.edits = {}  # original shader id -> replacement ResourceId

    def close(self):
        if self.controller is not None:
            self.controller.Shutdown()
        if self.cap is not None:
            self.cap.Shutdown()
        self.cap = self.controller = self.path = None
        self.reset()

    def open(self, path):
        self.close()
        cap = rd.OpenCaptureFile()
        try:
            result = cap.OpenFile(path, "", None)
            if not result.OK():
                raise RequestError(f"cannot open {path}: {result.Message()}")
            support = cap.LocalReplaySupport()
            if support != rd.ReplaySupport.Supported:
                raise RequestError(f"{path} cannot be replayed on this machine ({ename(support)})")
            result, controller = cap.OpenCapture(rd.ReplayOptions(), None)
            if not result.OK():
                raise RequestError(f"cannot replay {path}: {result.Message()}")
        except BaseException:
            cap.Shutdown()
            raise
        self.cap, self.controller, self.path = cap, controller, path
        self.sdfile = controller.GetStructuredFile()
        for res in controller.GetResources():
            self.ids[int(res.resourceId)] = res.resourceId
            self.names[int(res.resourceId)] = res.name
            self.resources[int(res.resourceId)] = res
        self.textures = {int(t.resourceId): t for t in controller.GetTextures()}
        self.buffers = {int(b.resourceId): b for b in controller.GetBuffers()}
        self.index_actions(controller.GetRootActions(), 0, ())
        if self.actions:
            self.seek(self.actions[-1][0].eventId)

    def index_actions(self, actions, depth, markers):
        for action in actions:
            self.actions.append((action, depth, markers))
            self.by_event[action.eventId] = action
            if action.children:
                self.index_actions(action.children, depth + 1, markers + (self.name(action),))

    def require_open(self):
        if self.controller is None:
            raise RequestError("no capture is open; call open_capture first")

    @property
    def ctl(self):
        self.require_open()
        return self.controller

    def seek(self, event_id):
        """Move the replay to event_id (None keeps the current event) and return it."""
        ctl = self.ctl
        if event_id is None:
            event_id = self.event
        if event_id is None:
            raise RequestError("capture has no actions")
        if event_id != self.event:
            ctl.SetFrameEvent(event_id, True)
            self.event = event_id
        return event_id

    def name(self, action):
        return action.GetName(self.sdfile)

    def action_at(self, event_id):
        action = self.by_event.get(event_id)
        if action is not None:
            return action
        for candidate, _, _ in self.actions:
            if any(ev.eventId == event_id for ev in candidate.events):
                return candidate
        raise RequestError(f"no action contains event {event_id}")

    def rid(self, value):
        self.require_open()
        rid = self.ids.get(int(value))
        if rid is None:
            raise RequestError(f"unknown resource id {value}")
        return rid

    def res(self, rid):
        key = int(rid)
        if key == 0:
            return None
        return {"id": key, "name": self.names.get(key, f"Resource {key}")}


replay = Replay()


# ---- capture lifetime -------------------------------------------------------


@rpc
def version():
    return {"version": rd.GetVersionString(), "commit": rd.GetCommitHash()}


@rpc
def open_capture(path):
    replay.open(os.path.abspath(os.path.expanduser(path)))
    return capture_summary()


@rpc
def close_capture():
    replay.close()
    return {"closed": True}


@rpc
def inspect_capture_file(path, thumbnail_size=512):
    path = os.path.abspath(os.path.expanduser(path))
    cap = rd.OpenCaptureFile()
    try:
        result = cap.OpenFile(path, "", None)
        if not result.OK():
            raise RequestError(f"cannot open {path}: {result.Message()}")
        thumbnail = cap.GetThumbnail(rd.FileType.PNG, thumbnail_size)
        return {
            "path": path,
            "api": cap.DriverName(),
            "machine": cap.RecordedMachineIdent(),
            "local_replay": ename(cap.LocalReplaySupport()),
            "has_callstacks": cap.HasCallstacks(),
            "bytes": os.path.getsize(path),
            "thumbnail_png": base64.b64encode(thumbnail.data).decode() if thumbnail.data else None,
        }
    finally:
        cap.Shutdown()


@rpc
def export_capture(path, format=None):
    replay.require_open()
    path = os.path.abspath(os.path.expanduser(path))
    formats = {f.extension: f for f in replay.cap.GetCaptureFileFormats() if f.convertSupported}
    if format is None:
        format = next((ext for ext in sorted(formats, key=len, reverse=True) if path.endswith("." + ext)), None)
    if format not in formats:
        raise RequestError(f"format must be one of {sorted(formats)} (or implied by the file extension)")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    result = replay.cap.Convert(path, format, None, None)
    if not result.OK():
        raise RequestError(f"export failed: {result.Message()}")
    return {"path": path, "format": format, "description": formats[format].description,
            "bytes": os.path.getsize(path)}


@rpc
def capture_summary():
    ctl = replay.ctl
    props = ctl.GetAPIProperties()
    frame = ctl.GetFrameInfo()
    counts = {}
    for action, _, _ in replay.actions:
        for flag in ("Drawcall", "Dispatch", "Clear", "Copy", "Resolve", "Present", "PushMarker"):
            if action.flags & getattr(rd.ActionFlags, flag):
                counts[flag] = counts.get(flag, 0) + 1
    actions = replay.actions
    return {
        "path": replay.path,
        "api": ename(props.pipelineType),
        "vendor": ename(props.vendor),
        "degraded": props.degraded,
        "shader_debugging": props.shaderDebugging,
        "pixel_history": props.pixelHistory,
        "machine": replay.cap.RecordedMachineIdent(),
        "frame_number": frame.frameNumber,
        "file_bytes": frame.compressedFileSize,
        "event_range": [actions[0][0].eventId, actions[-1][0].eventId] if actions else None,
        "actions": len(actions),
        "action_counts": counts,
        "textures": len(replay.textures),
        "buffers": len(replay.buffers),
        "resources": len(replay.ids),
        "debug_messages": len(ctl.GetDebugMessages()),
        "current_event": replay.event,
        "edited_shaders": [replay.res(replay.ids[key]) for key in replay.edits],
    }


# ---- actions and API calls --------------------------------------------------


def action_json(action, depth=None, markers=()):
    flags = action.flags
    out = {"event_id": action.eventId, "name": replay.name(action), "flags": ename(flags)}
    if depth is not None:
        out["depth"] = depth
    if markers:
        out["markers"] = list(markers)
    if flags & rd.ActionFlags.Drawcall:
        out["num_indices"] = action.numIndices
        out["num_instances"] = action.numInstances
    if flags & rd.ActionFlags.Dispatch:
        out["dispatch"] = list(action.dispatchDimension)
    if flags & (rd.ActionFlags.Copy | rd.ActionFlags.Resolve):
        out["source"] = replay.res(action.copySource)
        out["destination"] = replay.res(action.copyDestination)
    outputs = [replay.res(o) for o in action.outputs if int(o)]
    if outputs:
        out["outputs"] = outputs
    if int(action.depthOut):
        out["depth_output"] = replay.res(action.depthOut)
    if action.children:
        out["children"] = len(action.children)
    return out


@rpc
def list_actions(start_event=None, end_event=None, name_filter=None, kinds=(), max_depth=None,
                 offset=0, limit=200):
    replay.require_open()
    needle = name_filter.lower() if name_filter else None
    mask = 0
    for kind in kinds:
        mask |= parse_enum(rd.ActionFlags, kind, "action kind")
    rows = [
        (action, depth, markers)
        for action, depth, markers in replay.actions
        if (start_event is None or action.eventId >= start_event)
        and (end_event is None or action.eventId <= end_event)
        and (max_depth is None or depth <= max_depth)
        and (not mask or action.flags & mask)
        and (needle is None or needle in replay.name(action).lower())
    ]
    return {
        "total": len(rows),
        "offset": offset,
        "actions": [action_json(*row) for row in rows[offset:offset + limit]],
    }


def sd_json(obj, depth, max_depth, max_items):
    basetype = ename(obj.type.basetype)
    if basetype in ("Struct", "Chunk", "Array"):
        count = obj.NumChildren()
        if depth >= max_depth:
            return f"<{obj.type.name}: {count} children>"
        children = [obj.GetChild(i) for i in range(min(count, max_items))]
        if basetype != "Array":
            return {c.name: sd_json(c, depth + 1, max_depth, max_items) for c in children}
        items = [sd_json(c, depth + 1, max_depth, max_items) for c in children]
        if count > max_items:
            items.append(f"<{count - max_items} more>")
        return items
    if basetype == "Null":
        return None
    if basetype == "Resource":
        return replay.res(obj.AsResourceId())
    if basetype == "Buffer":
        return f"<{obj.type.byteSize} byte buffer>"
    if basetype in ("String", "Character"):
        return obj.AsString()
    if basetype == "Boolean":
        return obj.AsBool()
    if basetype == "Float":
        return obj.AsFloat()
    # Enums and flags carry their stringified name alongside the integer.
    return obj.data.string or obj.AsInt()


@rpc
def get_api_calls(event_id, max_depth=6, max_items=64):
    replay.require_open()
    action = replay.action_at(event_id)
    calls = []
    for ev in action.events:
        chunk = replay.sdfile.chunks[ev.chunkIndex]
        calls.append({
            "event_id": ev.eventId,
            "function": chunk.name,
            "params": sd_json(chunk, 0, max_depth, max_items),
        })
    return {"action": action_json(action), "calls": calls}


# ---- pipeline state ---------------------------------------------------------


def texture_json(tex):
    return {
        "texture_type": ename(tex.type), "format": tex.format.Name(),
        "size": [tex.width, tex.height, tex.depth], "mips": tex.mips,
        "array_size": tex.arraysize, "samples": tex.msSamp,
        "usage": ename(tex.creationFlags), "bytes": tex.byteSize,
    }


def descriptor_json(desc):
    out = {"resource": replay.res(desc.resource), "format": desc.format.Name()}
    tex = replay.textures.get(int(desc.resource))
    if tex is not None:
        out["size"] = [tex.width, tex.height, tex.depth]
        out["mip"] = desc.firstMip
        out["slice"] = desc.firstSlice
    elif int(desc.resource) in replay.buffers:
        out["offset"] = desc.byteOffset
        out["size"] = desc.byteSize
    return out


def stencil_json(face):
    return {
        "function": ename(face.function), "ref": face.reference,
        "compare_mask": face.compareMask, "write_mask": face.writeMask,
        "pass": ename(face.passOperation), "fail": ename(face.failOperation),
        "depth_fail": ename(face.depthFailOperation),
    }


def blend_json(blend):
    def equation(eq):
        return f"{ename(eq.source)} {ename(eq.operation)} {ename(eq.destination)}"

    return {
        "enabled": blend.enabled,
        "color": equation(blend.colorBlend),
        "alpha": equation(blend.alphaBlend),
        "write_mask": "".join(c for i, c in enumerate("RGBA") if blend.writeMask & (1 << i)),
        "logic_op": ename(blend.logicOperation) if blend.logicOperationEnabled else None,
    }


@rpc
def get_pipeline_state(event_id=None):
    event_id = replay.seek(event_id)
    pipe = replay.ctl.GetPipelineState()
    action = replay.action_at(event_id)
    shaders = {}
    for name in SHADER_STAGES:
        stage = getattr(rd.ShaderStage, name)
        if int(pipe.GetShader(stage)):
            shaders[name] = {"shader": replay.res(pipe.GetShader(stage)),
                             "entry_point": pipe.GetShaderEntryPoint(stage)}
    out = {
        "event_id": event_id,
        "action": replay.name(action),
        "graphics_pipeline": replay.res(pipe.GetGraphicsPipelineObject()),
        "compute_pipeline": replay.res(pipe.GetComputePipelineObject()),
        "shaders": shaders,
    }
    if action.flags & rd.ActionFlags.Dispatch:
        return out

    ib = pipe.GetIBuffer()
    out["topology"] = ename(pipe.GetPrimitiveTopology())
    out["index_buffer"] = {
        "buffer": replay.res(ib.resourceId), "offset": ib.byteOffset,
        "index_bytes": ib.byteStride, "restart": pipe.IsRestartEnabled(),
    } if int(ib.resourceId) else None
    out["vertex_buffers"] = [
        {"slot": i, "buffer": replay.res(vb.resourceId), "offset": vb.byteOffset, "stride": vb.byteStride}
        for i, vb in enumerate(pipe.GetVBuffers()) if int(vb.resourceId)
    ]
    out["vertex_inputs"] = [
        {"name": a.name, "format": a.format.Name(), "slot": a.vertexBuffer,
         "offset": a.byteOffset, "per_instance": a.perInstance, "used": a.used}
        for a in pipe.GetVertexInputs()
    ]
    vp, sc = pipe.GetViewport(0), pipe.GetScissor(0)
    out["viewport"] = {"x": vp.x, "y": vp.y, "width": vp.width, "height": vp.height,
                       "depth": [vp.minDepth, vp.maxDepth]}
    out["scissor"] = {"x": sc.x, "y": sc.y, "width": sc.width, "height": sc.height,
                      "enabled": sc.enabled}
    raster = pipe.GetRasterState()
    out["raster"] = {"fill": ename(raster.fillMode), "cull": ename(raster.cullMode),
                     "front_ccw": raster.frontCCW}
    depth = pipe.GetDepthTestState()
    out["depth"] = {
        "test": depth.depthEnable, "write": depth.depthWrites, "function": ename(depth.depthFunction),
        "bounds": [depth.minDepthBounds, depth.maxDepthBounds] if depth.depthBounds else None,
    }
    front, back = pipe.GetStencilFaces()
    out["stencil"] = {"enabled": pipe.IsStencilTestEnabled(),
                      "front": stencil_json(front), "back": stencil_json(back)}
    out["blend_factor"] = list(pipe.GetBlendFactor())
    blends = pipe.GetColorBlends()
    out["color_targets"] = [
        {"index": i, **descriptor_json(target), "blend": blend_json(blends[i]) if i < len(blends) else None}
        for i, target in enumerate(pipe.GetOutputTargets()) if int(target.resource)
    ]
    depth_target = pipe.GetDepthTarget()
    out["depth_target"] = descriptor_json(depth_target) if int(depth_target.resource) else None
    return out


# ---- shaders ----------------------------------------------------------------


def bound_shader(event_id, stage):
    event_id = replay.seek(event_id)
    pipe = replay.ctl.GetPipelineState()
    refl = pipe.GetShaderReflection(stage)
    if refl is None:
        raise RequestError(f"no {ename(stage)} shader is bound at event {event_id}")
    if stage == rd.ShaderStage.Compute:
        pipeline = pipe.GetComputePipelineObject()
    else:
        pipeline = pipe.GetGraphicsPipelineObject()
    return event_id, pipe, pipeline, refl


def signature_json(sig):
    return {
        "name": sig.varName or sig.semanticIdxName, "semantic": sig.semanticIdxName,
        "builtin": ename(sig.systemValue), "type": ename(sig.varType),
        "components": sig.compCount, "location": sig.regIndex,
    }


def binding_json(index, item):
    return {"index": index, "name": item.name, "set": item.fixedBindSetOrSpace,
            "binding": item.fixedBindNumber, "array_size": item.bindArraySize}


@rpc
def get_shader(event_id=None, stage="pixel", disassembly_target=None, include_disassembly=True,
               include_source=True):
    stage = parse_stage(stage)
    event_id, _, pipeline, refl = bound_shader(event_id, stage)
    out = {
        "event_id": event_id,
        "stage": ename(stage),
        "shader": replay.res(refl.resourceId),
        "entry_point": refl.entryPoint,
        "encoding": ename(refl.encoding),
        "inputs": [signature_json(s) for s in refl.inputSignature],
        "outputs": [signature_json(s) for s in refl.outputSignature],
        "constant_blocks": [
            {**binding_json(i, cb), "bytes": cb.byteSize, "variables": [v.name for v in cb.variables]}
            for i, cb in enumerate(refl.constantBlocks)
        ],
        "read_only_resources": [binding_json(i, r) for i, r in enumerate(refl.readOnlyResources)],
        "read_write_resources": [binding_json(i, r) for i, r in enumerate(refl.readWriteResources)],
        "samplers": [binding_json(i, s) for i, s in enumerate(refl.samplers)],
        "debuggable": refl.debugInfo.debuggable,
    }
    if stage == rd.ShaderStage.Compute:
        out["threads_per_group"] = list(refl.dispatchThreadsDimension)
    if not refl.debugInfo.debuggable:
        out["debug_status"] = refl.debugInfo.debugStatus
    if include_source and refl.debugInfo.files:
        out["source_files"] = [{"name": f.filename, "contents": f.contents} for f in refl.debugInfo.files]
    if include_disassembly:
        targets = list(replay.ctl.GetDisassemblyTargets(True))
        target = disassembly_target or targets[0]
        if target not in targets:
            raise RequestError(f"unknown disassembly target '{target}', available: {targets}")
        out["disassembly_targets"] = targets
        out["disassembly_target"] = target
        out["disassembly"] = replay.ctl.DisassembleShader(pipeline, refl, target)
    return out


@rpc
def get_shader_bindings(event_id=None, stage="pixel", include_contents=True, only_used=True):
    stage = parse_stage(stage)
    event_id, pipe, pipeline, refl = bound_shader(event_id, stage)
    ctl = replay.ctl

    def reflected(items, index):
        return items[index].name if 0 <= index < len(items) else None

    constant_blocks = []
    for used in pipe.GetConstantBlocks(stage, only_used):
        access, desc = used.access, used.descriptor
        block = {
            "index": access.index, "array_element": access.arrayElement,
            "name": reflected(refl.constantBlocks, access.index),
            "buffer": replay.res(desc.resource), "offset": desc.byteOffset, "size": desc.byteSize,
        }
        if include_contents and 0 <= access.index < len(refl.constantBlocks):
            variables = ctl.GetCBufferVariableContents(
                pipeline, refl.resourceId, stage, pipe.GetShaderEntryPoint(stage), access.index,
                desc.resource, desc.byteOffset, desc.byteSize)
            block["variables"] = [var_to_json(v) for v in variables]
        constant_blocks.append(block)

    def resources(used_list, items):
        return [
            {"index": u.access.index, "array_element": u.access.arrayElement,
             "name": reflected(items, u.access.index), "type": ename(u.descriptor.type),
             **descriptor_json(u.descriptor)}
            for u in used_list
        ]

    samplers = []
    for used in pipe.GetSamplers(stage, only_used):
        s = used.sampler
        samplers.append({
            "index": used.access.index, "name": reflected(refl.samplers, used.access.index),
            "filter": [ename(s.filter.minify), ename(s.filter.magnify), ename(s.filter.mip)],
            "address": [ename(s.addressU), ename(s.addressV), ename(s.addressW)],
            "lod": [s.minLOD, s.maxLOD], "mip_bias": s.mipBias,
            "max_anisotropy": s.maxAnisotropy, "compare": ename(s.compareFunction),
        })
    return {
        "event_id": event_id,
        "stage": ename(stage),
        "constant_blocks": constant_blocks,
        "read_only_resources": resources(pipe.GetReadOnlyResources(stage, only_used), refl.readOnlyResources),
        "read_write_resources": resources(pipe.GetReadWriteResources(stage, only_used), refl.readWriteResources),
        "samplers": samplers,
    }


# ---- shader editing ---------------------------------------------------------


def original_shader(rid):
    """The captured shader behind rid, which may be one of our replacements."""
    for key, replacement in replay.edits.items():
        if int(replacement) == int(rid):
            return replay.ids[key]
    return rid


def refresh():
    """Replay up to the current event again, after replacements or a full-frame replay."""
    current, replay.event = replay.event, None
    replay.seek(current)


@rpc
def edit_shader(source, stage="pixel", event_id=None, entry_point="main", encoding=None):
    stage = parse_stage(stage)
    event_id, pipe, _, refl = bound_shader(event_id, stage)
    ctl = replay.ctl
    supported = [rd.ShaderEncoding(e) for e in ctl.GetTargetShaderEncodings()]
    if encoding is None:
        textual = [e for e in supported if rd.IsTextRepresentation(e)]
        if not textual:
            raise RequestError("this API accepts no source-level shader encodings")
        chosen = refl.encoding if refl.encoding in textual else textual[0]
    else:
        chosen = parse_enum(rd.ShaderEncoding, encoding, "shader encoding")
        if chosen not in supported:
            raise RequestError(f"{chosen.name} is not accepted here; use one of {[e.name for e in supported]}")

    built, messages = ctl.BuildTargetShader(entry_point, chosen, source.encode(), refl.debugInfo.compileFlags, stage)
    if not int(built):
        raise RequestError(f"shader failed to compile:\n{messages}")
    original = original_shader(pipe.GetShader(stage))
    previous = replay.edits.pop(int(original), None)
    if previous is not None:
        ctl.RemoveReplacement(original)
        ctl.FreeTargetResource(previous)
    ctl.ReplaceResource(original, built)
    replay.edits[int(original)] = built
    replay.ids[int(built)] = built
    replay.names[int(built)] = f"Edited {replay.names.get(int(original), int(original))}"
    refresh()
    return {"event_id": event_id, "stage": ename(stage), "original": replay.res(original),
            "replacement": replay.res(built), "encoding": chosen.name, "compiler_output": messages}


@rpc
def revert_shaders(shader_id=None):
    ctl = replay.ctl
    if shader_id is None:
        keys = list(replay.edits)
    else:
        keys = [int(original_shader(replay.rid(shader_id)))]
        if keys[0] not in replay.edits:
            raise RequestError(f"shader {shader_id} has not been edited")
    for key in keys:
        ctl.RemoveReplacement(replay.ids[key])
        ctl.FreeTargetResource(replay.edits.pop(key))
    if keys:
        refresh()
    return {"reverted": [replay.res(replay.ids[key]) for key in keys]}


# ---- resources ----------------------------------------------------------------


@rpc
def list_resources(kind=None, name_filter=None, offset=0, limit=200):
    needle = name_filter.lower() if name_filter else None
    rows = []
    for res in replay.ctl.GetResources():
        if kind and ename(res.type).lower() != kind.lower():
            continue
        if needle and needle not in res.name.lower():
            continue
        key = int(res.resourceId)
        row = {"id": key, "name": res.name, "type": ename(res.type)}
        if key in replay.textures:
            row.update(texture_json(replay.textures[key]))
        elif key in replay.buffers:
            row["bytes"] = replay.buffers[key].length
            row["usage"] = ename(replay.buffers[key].creationFlags)
        rows.append(row)
    return {"total": len(rows), "offset": offset, "resources": rows[offset:offset + limit]}


@rpc
def get_resource_usage(resource_id):
    rid = replay.rid(resource_id)
    return {
        "resource": replay.res(rid),
        "usage": [{"event_id": u.eventId, "usage": ename(u.usage)} for u in replay.ctl.GetUsage(rid)],
    }


@rpc
def get_resource(resource_id, max_creation_calls=8):
    rid = replay.rid(resource_id)
    desc = replay.resources.get(int(rid))
    if desc is None:
        raise RequestError(f"resource {int(rid)} has no description (it was created by edit_shader)")
    out = {
        **replay.res(rid),
        "type": ename(desc.type),
        "parents": [replay.res(p) for p in desc.parentResources],
        "derived": [replay.res(d) for d in desc.derivedResources],
    }
    if int(rid) in replay.textures:
        out.update(texture_json(replay.textures[int(rid)]))
    elif int(rid) in replay.buffers:
        buf = replay.buffers[int(rid)]
        out.update(bytes=buf.length, usage=ename(buf.creationFlags), gpu_address=buf.gpuAddress or None)
    chunks = desc.initialisationChunks
    out["creation_calls"] = [
        {"function": replay.sdfile.chunks[i].name, "params": sd_json(replay.sdfile.chunks[i], 0, 4, 32)}
        for i in chunks[:max_creation_calls]
    ]
    if len(chunks) > max_creation_calls:
        out["more_creation_calls"] = len(chunks) - max_creation_calls
    out["events_using"] = len(replay.ctl.GetUsage(rid))
    return out


def texture_at(resource_id, event_id, target):
    """Pick an explicit texture, or the color/depth target bound at the event."""
    event_id = replay.seek(event_id)
    if resource_id is not None:
        rid = replay.rid(resource_id)
    elif target == "depth":
        rid = replay.ctl.GetPipelineState().GetDepthTarget().resource
    else:
        outputs = replay.ctl.GetPipelineState().GetOutputTargets()
        index = int(target or 0)
        rid = outputs[index].resource if index < len(outputs) else rd.ResourceId.Null()
    if not int(rid):
        raise RequestError(f"no {target or 0} target is bound at event {event_id}")
    tex = replay.textures.get(int(rid))
    if tex is None:
        raise RequestError(f"resource {int(rid)} is not a texture")
    return event_id, rid, tex


@rpc
def save_texture(path, resource_id=None, event_id=None, target=None, mip=0, slice=0, sample=0,
                 alpha="preserve", black_point=None, white_point=None):
    event_id, rid, tex = texture_at(resource_id, event_id, target)
    path = os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    extension = os.path.splitext(path)[1].lstrip(".").lower() or "png"
    save = rd.TextureSave()
    save.resourceId = rid
    save.destType = parse_enum(rd.FileType, {"jpeg": "jpg"}.get(extension, extension), "file type")
    save.mip = mip
    save.slice.sliceIndex = slice
    save.sample.sampleIndex = sample
    alpha = {"checkerboard": "BlendToCheckerboard"}.get(alpha, alpha)
    save.alpha = parse_enum(rd.AlphaMapping, alpha, "alpha mapping")
    if black_point is not None:
        save.comp.blackPoint = black_point
    if white_point is not None:
        save.comp.whitePoint = white_point
    result = replay.ctl.SaveTexture(save, path)
    if not result.OK():
        raise RequestError(f"saving texture failed: {result.Message()}")
    return {"path": path, "event_id": event_id, "texture": replay.res(rid), **texture_json(tex),
            "mip": mip, "slice": slice, "sample": sample}


@rpc
def texture_range(resource_id=None, event_id=None, target=None, mip=0, slice=0, sample=0):
    event_id, rid, tex = texture_at(resource_id, event_id, target)
    low, high = replay.ctl.GetMinMax(rid, rd.Subresource(mip, slice, sample), rd.CompType.Typeless)
    return {"event_id": event_id, "texture": replay.res(rid), "format": tex.format.Name(),
            "min": pixel_json(low, tex.format), "max": pixel_json(high, tex.format)}


@rpc
def texture_histogram(resource_id=None, event_id=None, target=None, mip=0, slice=0, sample=0,
                      channels="rgb", buckets=16, min_value=None, max_value=None):
    event_id, rid, tex = texture_at(resource_id, event_id, target)
    if 256 % buckets:
        raise RequestError("buckets must divide 256 (1, 2, 4, ..., 256)")
    mask = tuple(c in channels.lower() for c in "rgba")
    if not any(mask):
        raise RequestError("channels must name at least one of r, g, b, a")
    sub = rd.Subresource(mip, slice, sample)
    if min_value is None or max_value is None:
        low, high = replay.ctl.GetMinMax(rid, sub, rd.CompType.Typeless)
        selected = [i for i, on in enumerate(mask) if on]
        if min_value is None:
            min_value = min(pixel_json(low, tex.format)[i] for i in selected)
        if max_value is None:
            max_value = max(pixel_json(high, tex.format)[i] for i in selected)
    if max_value <= min_value:
        max_value = min_value + 1
    counts = replay.ctl.GetHistogram(rid, sub, rd.CompType.Typeless, min_value, max_value, mask)
    group = len(counts) // buckets
    width = (max_value - min_value) / buckets
    return {
        "event_id": event_id, "texture": replay.res(rid), "format": tex.format.Name(),
        "channels": "".join(c for c, on in zip("rgba", mask, strict=True) if on),
        "range": [min_value, max_value],
        "buckets": [
            {"from": min_value + i * width, "to": min_value + (i + 1) * width,
             "count": sum(counts[i * group:(i + 1) * group])}
            for i in range(buckets)
        ],
    }


@rpc
def pick_pixel(x, y, resource_id=None, event_id=None, target=None, mip=0, slice=0, sample=0):
    event_id, rid, tex = texture_at(resource_id, event_id, target)
    value = replay.ctl.PickPixel(rid, x, y, rd.Subresource(mip, slice, sample), rd.CompType.Typeless)
    return {"event_id": event_id, "texture": replay.res(rid), "format": tex.format.Name(),
            "x": x, "y": y, "value": pixel_json(value, tex.format)}


REJECTIONS = (
    "backfaceCulled", "depthClipped", "viewClipped", "scissorClipped", "shaderDiscarded",
    "depthTestFailed", "stencilTestFailed", "depthBoundsFailed", "sampleMasked",
    "predicationSkipped", "unboundPS",
)


@rpc
def pixel_history(x, y, resource_id=None, event_id=None, target=None, mip=0, slice=0, sample=0):
    event_id, rid, tex = texture_at(resource_id, event_id, target)
    if not replay.ctl.GetAPIProperties().pixelHistory:
        raise RequestError("pixel history is not supported for this capture")
    mods = replay.ctl.PixelHistory(rid, x, y, rd.Subresource(mip, slice, sample), rd.CompType.Typeless)

    def value(v):
        return {"color": pixel_json(v.col, tex.format), "depth": v.depth, "stencil": v.stencil}

    history = []
    for mod in mods:
        history.append({
            "event_id": mod.eventId,
            "action": action_name(mod.eventId),
            "primitive": mod.primitiveID,
            "passed": mod.Passed(),
            "rejected_by": [r for r in REJECTIONS if getattr(mod, r)],
            "before": value(mod.preMod),
            "shader_output": value(mod.shaderOut),
            "after": value(mod.postMod),
        })
    return {"texture": replay.res(rid), "format": tex.format.Name(), "x": x, "y": y,
            "up_to_event": event_id, "history": history}


BUFFER_FORMATS = {
    "float32": "f", "float16": "e", "float64": "d", "uint8": "B", "int8": "b",
    "uint16": "H", "int16": "h", "uint32": "I", "int32": "i", "uint64": "Q", "int64": "q",
}


@rpc
def get_buffer_data(resource_id, offset=0, length=256, format="hex", stride=None):
    rid = replay.rid(resource_id)
    buf = replay.buffers.get(int(rid))
    if buf is None:
        raise RequestError(f"resource {int(rid)} is not a buffer")
    data = replay.ctl.GetBufferData(rid, offset, length)
    out = {"buffer": replay.res(rid), "offset": offset, "length": len(data), "buffer_bytes": buf.length}
    if format == "hex":
        out["hex"] = [f"{offset + i:08x}: {data[i:i + 16].hex(' ')}" for i in range(0, len(data), 16)]
        return out
    code = BUFFER_FORMATS.get(format)
    if code is None:
        raise RequestError(f"unknown format '{format}', expected hex or one of {', '.join(BUFFER_FORMATS)}")
    size = struct.calcsize(code)
    values = list(struct.unpack_from(f"<{len(data) // size}{code}", data))
    if stride:
        step = max(stride // size, 1)
        values = [values[i:i + step] for i in range(0, len(values), step)]
    out["values"] = values
    return out


# ---- mesh data --------------------------------------------------------------


def read_indices(buffer, offset, index_bytes, count, base_vertex):
    code = {1: "B", 2: "H", 4: "I"}[index_bytes]
    data = replay.ctl.GetBufferData(buffer, offset, count * index_bytes)
    return [i + base_vertex for i in struct.unpack_from(f"<{len(data) // index_bytes}{code}", data)]


def vertex_inputs(action, start, count, instance):
    pipe = replay.ctl.GetPipelineState()
    end = min(start + count, action.numIndices)
    if action.flags & rd.ActionFlags.Indexed:
        ib = pipe.GetIBuffer()
        indices = read_indices(ib.resourceId, ib.byteOffset + (action.indexOffset + start) * ib.byteStride,
                               ib.byteStride, max(end - start, 0), action.baseVertex)
    else:
        indices = [action.vertexOffset + i for i in range(start, end)]
    vbs = pipe.GetVBuffers()
    data = {}
    attributes = []
    vertices = [{"index": i} for i in indices]
    for attr in pipe.GetVertexInputs():
        if not attr.used:
            continue
        vb = vbs[attr.vertexBuffer]
        if int(vb.resourceId) not in data:
            data[int(vb.resourceId)] = replay.ctl.GetBufferData(vb.resourceId, vb.byteOffset, 0)
        blob = data[int(vb.resourceId)]
        attributes.append({"name": attr.name, "format": attr.format.Name()})
        for vertex in vertices:
            element = vertex["index"]
            if attr.perInstance:
                element = action.instanceOffset + instance // max(attr.instanceRate, 1)
            vertex[attr.name] = unpack_element(attr.format, blob, element * vb.byteStride + attr.byteOffset)
    return attributes, vertices


def shader_outputs(stage, start, count, instance):
    pipe = replay.ctl.GetPipelineState()
    postvs = replay.ctl.GetPostVSData(instance, 0, stage)
    if not int(postvs.vertexResourceId):
        raise RequestError(f"no post-transform data: {postvs.status}")
    if stage == rd.MeshDataStage.VSOut:
        shader = rd.ShaderStage.Vertex
    elif int(pipe.GetShader(rd.ShaderStage.Geometry)):
        shader = rd.ShaderStage.Geometry
    else:
        shader = rd.ShaderStage.Domain
    refl = pipe.GetShaderReflection(shader)

    # Outputs are stored position first, then in signature order. Some APIs pad
    # elements so they never straddle a 16-byte boundary.
    aligned = pipe.HasAlignedPostVSData(stage)
    signature = sorted(refl.outputSignature, key=lambda s: s.systemValue != rd.ShaderBuiltin.Position)
    layout = []
    offset = 0
    for sig in signature:
        fmt = rd.ResourceFormat()
        fmt.type = rd.ResourceFormatType.Regular
        fmt.compType = rd.VarTypeCompType(sig.varType)
        fmt.compByteWidth = 8 if ename(sig.varType) in ("Double", "SLong", "ULong") else 4
        fmt.compCount = sig.compCount
        size = fmt.compByteWidth * fmt.compCount
        if aligned and offset % 16 + size > 16:
            offset += 16 - offset % 16
        layout.append((sig.varName or sig.semanticIdxName, fmt, offset))
        offset += size

    end = min(start + count, postvs.numIndices)
    if int(postvs.indexResourceId):
        indices = read_indices(postvs.indexResourceId,
                               postvs.indexByteOffset + start * postvs.indexByteStride,
                               postvs.indexByteStride, max(end - start, 0), postvs.baseVertex)
    else:
        indices = list(range(start, end))
    blob = replay.ctl.GetBufferData(postvs.vertexResourceId, postvs.vertexByteOffset, 0)
    vertices = []
    for index in indices:
        vertex = {"index": index}
        for name, fmt, element_offset in layout:
            vertex[name] = unpack_element(fmt, blob, index * postvs.vertexByteStride + element_offset)
        vertices.append(vertex)
    attributes = [{"name": name, "format": fmt.Name()} for name, fmt, _ in layout]
    return attributes, vertices


@rpc
def get_mesh_data(event_id=None, stage="vs_in", start=0, count=32, instance=0):
    event_id = replay.seek(event_id)
    action = replay.action_at(event_id)
    if not action.flags & rd.ActionFlags.Drawcall:
        raise RequestError(f"event {event_id} is not a draw")
    if stage == "vs_in":
        attributes, vertices = vertex_inputs(action, start, count, instance)
    elif stage in ("vs_out", "gs_out"):
        mesh_stage = rd.MeshDataStage.VSOut if stage == "vs_out" else rd.MeshDataStage.GSOut
        attributes, vertices = shader_outputs(mesh_stage, start, count, instance)
    else:
        raise RequestError("stage must be vs_in, vs_out or gs_out")
    return {"event_id": event_id, "stage": stage, "num_indices": action.numIndices,
            "attributes": attributes, "vertices": vertices}


# ---- shader debugging -------------------------------------------------------


def start_trace(event_id, mode, x, y, sample, primitive, vertex, instance, view, group, thread):
    ctl = replay.ctl
    no_preference = rd.ReplayController.NoPreference
    if mode == "pixel":
        if x is None or y is None:
            raise RequestError("pixel debugging needs x and y")
        inputs = rd.DebugPixelInputs()
        inputs.sample = no_preference if sample is None else sample
        inputs.primitive = no_preference if primitive is None else primitive
        inputs.view = view
        return ctl.DebugPixel(x, y, inputs)
    if mode == "vertex":
        if vertex is None:
            raise RequestError("vertex debugging needs a vertex number")
        action = replay.action_at(event_id)
        index = vertex
        if action.flags & rd.ActionFlags.Indexed:
            ib = ctl.GetPipelineState().GetIBuffer()
            index = read_indices(ib.resourceId, ib.byteOffset + (action.indexOffset + vertex) * ib.byteStride,
                                 ib.byteStride, 1, 0)[0]
        return ctl.DebugVertex(vertex, instance, index, view)
    if mode == "compute":
        if group is None or thread is None:
            raise RequestError("compute debugging needs group and thread")
        return ctl.DebugThread(tuple(group), tuple(thread))
    raise RequestError("mode must be pixel, vertex or compute")


PATH_TOKEN = re.compile(r"\[\d+\]|[^.\[\]]+")


def mapping_tuple(mapping):
    refs = tuple((r.name, r.component, ename(r.type)) for r in mapping.variables)
    return mapping.name, ename(mapping.type), mapping.rows, mapping.columns, refs


def register_base(path):
    return PATH_TOKEN.findall(path)[0]


def register_value(node):
    members = node.get("members")
    if isinstance(members, list):
        return {m["name"]: register_value(m) for m in members}
    return node.get("value", members)


def flatten(node):
    """Scalar values of a register in declaration order, row-major for matrices."""
    members = node.get("members")
    if isinstance(members, list):
        return [v for m in members for v in flatten(m)]
    value = node.get("value")
    if not isinstance(value, list):
        return [] if value is None else [value]
    return [v for row in value for v in (row if isinstance(row, list) else [row])]


def lookup(registers, path):
    node = registers.get(path)
    if node is not None:
        return node
    tokens = PATH_TOKEN.findall(path)
    node = registers.get(tokens[0]) if tokens else None
    for token in tokens[1:]:
        members = node.get("members") if node else None
        if not isinstance(members, list):
            return None
        suffix = token if token.startswith("[") else "." + token
        node = next((m for m in members if m["name"] == token), None) or next(
            (m for m in members if m["name"].endswith(suffix)), None)
    return node


def shaped(values, rows, columns):
    if len(values) == 1:
        return values[0]
    if rows > 1 and columns > 0 and len(values) == rows * columns:
        return [values[r * columns:(r + 1) * columns] for r in range(rows)]
    return values


SHADER_EVENTS = ("GeneratedNanOrInf", "SampleLoadGather", "DebugBreak")
RESOURCE_REFS = ("ReadOnlyResource", "ReadWriteResource", "Sampler")


class DebugSession:
    """A finished shader trace, kept as plain data so it can be queried after the
    replay moves on.

    State k holds every register after k steps; steps[k] records the instruction
    about to run in that state and the changes that produced it, so the
    instruction executed to reach state k is steps[k - 1]'s next instruction.
    """

    def __init__(self, event_id, target, trace, refl, disassembly):
        self.event_id = event_id
        self.target = target
        self.stage = ename(trace.stage)
        self.shader = replay.res(refl.resourceId)
        self.files = [(f.filename, f.contents.splitlines()) for f in refl.debugInfo.files]
        self.disassembly = disassembly.splitlines()
        self.globals = [mapping_tuple(m) for m in trace.sourceVars]
        self.locations = {}
        for info in trace.instInfo:
            line = info.lineInfo
            self.locations[info.instruction] = (
                line.fileIndex, line.lineStart, line.disassemblyLine, [mapping_tuple(m) for m in info.sourceVars])
        self.initial = {v.name: var_to_json(v) for v in [*trace.inputs, *trace.constantBlocks]}
        self.steps = []  # (next instruction, events, callstack, [(register, value or None if removed)])

    def record(self, state):
        changes = []
        for change in state.changes:
            if change.after.name:
                changes.append((change.after.name, var_to_json(change.after)))
            elif change.before.name:
                changes.append((change.before.name, None))
        events = [e for e in SHADER_EVENTS if state.flags & getattr(rd.ShaderEvents, e)]
        self.steps.append((state.nextInstruction, events, tuple(state.callstack), changes))

    def check_step(self, step):
        last = len(self.steps) - 1
        if step is None:
            return last
        if not 0 <= step <= last:
            raise RequestError(f"step must be between 0 and {last}")
        return step

    def apply(self, registers, step):
        for name, value in self.steps[step][3]:
            if value is None:
                registers.pop(name, None)
            else:
                registers[name] = value

    def registers_at(self, step):
        registers = dict(self.initial)
        for k in range(step + 1):
            self.apply(registers, k)
        return registers

    def executed(self, step):
        return self.steps[step - 1][0] if step > 0 else None

    def step_location(self, step):
        if step == 0:
            return {"initialisation": True}
        return self.location(self.executed(step))

    def location(self, instruction):
        out = {"instruction": instruction}
        loc = self.locations.get(instruction)
        if loc is None:
            return out
        file_index, line, disassembly_line, _ = loc
        if 0 <= file_index < len(self.files):
            name, lines = self.files[file_index]
            out["source"] = f"{name}:{line}"
            if 0 < line <= len(lines):
                out["code"] = lines[line - 1].strip()
        if 0 < disassembly_line <= len(self.disassembly):
            out["disassembly_line"] = disassembly_line
            out["disassembly"] = self.disassembly[disassembly_line - 1].strip()
        return out

    def in_scope(self, instruction):
        loc = self.locations.get(instruction)
        return self.globals + (loc[3] if loc else [])

    def source_names(self, instruction):
        names = {}
        for name, _, _, _, refs in self.in_scope(instruction):
            for ref_name, _, _ in refs:
                names.setdefault(register_base(ref_name), set()).add(name)
        return names

    @staticmethod
    def evaluate(mapping, registers):
        """Value of a source variable, or None while none of its components are assigned."""
        name, type_name, rows, columns, refs = mapping
        if refs and refs[0][2] in RESOURCE_REFS:
            return {"name": name, "resource": refs[0][0]}
        values = []
        for ref_name, component, _ in refs:
            node = lookup(registers, ref_name)
            flat = flatten(node) if node else []
            values.append(flat[component] if component < len(flat) else None)
        if all(v is None for v in values):
            return None
        return {"name": name, "type": type_name, "value": shaped(values, rows, columns)}

    def values(self, mappings, registers):
        return [var for var in (self.evaluate(m, registers) for m in mappings) if var is not None]

    def summary(self):
        last = len(self.steps) - 1
        end = self.registers_at(last)
        events = {e: [k for k, step in enumerate(self.steps) if e in step[1]] for e in SHADER_EVENTS}
        global_names = {m[0] for m in self.globals}

        def kind(mapping):
            return mapping[4][0][2] if mapping[4] else None

        return {
            "event_id": self.event_id,
            "stage": self.stage,
            "target": self.target,
            "shader": self.shader,
            "total_steps": len(self.steps),
            "source_files": [name for name, _ in self.files],
            "source_mapped": any(loc[0] >= 0 for loc in self.locations.values()),
            "inputs": self.values([m for m in self.globals if kind(m) == "Input"], self.initial),
            "outputs": self.values([m for m in self.globals if kind(m) == "Variable"], end),
            "locals_at_end": self.values([m for m in self.in_scope(self.steps[last][0])
                                          if m[0] not in global_names and kind(m) not in RESOURCE_REFS], end),
            "nan_or_inf_steps": events["GeneratedNanOrInf"][:20],
            "sample_steps": len(events["SampleLoadGather"]),
            "debug_break_steps": events["DebugBreak"][:20],
        }


def debug_session():
    if replay.debug is None:
        raise RequestError("no shader has been debugged yet; call debug_shader first")
    return replay.debug


@rpc
def debug_shader(mode, event_id=None, x=None, y=None, sample=None, primitive=None, vertex=None,
                 instance=0, view=0, group=None, thread=None):
    event_id = replay.seek(event_id)
    ctl = replay.ctl
    if not ctl.GetAPIProperties().shaderDebugging:
        raise RequestError("shader debugging is not supported for this capture")
    trace = start_trace(event_id, mode, x, y, sample, primitive, vertex, instance, view, group, thread)
    if trace is None:
        raise RequestError("nothing to debug here")
    try:
        if trace.debugger is None:
            hint = " (pixel_history shows which draws touched this pixel)" if mode == "pixel" else ""
            raise RequestError(f"nothing to debug: no invocation ran for this {mode} or the shader is unsupported{hint}")
        _, _, pipeline, refl = bound_shader(event_id, trace.stage)
        target = {"mode": mode}
        if mode == "pixel":
            target.update(x=x, y=y, sample=sample, primitive=primitive)
        elif mode == "vertex":
            target.update(vertex=vertex, instance=instance)
        else:
            target.update(group=list(group), thread=list(thread))
        disassembly = ctl.DisassembleShader(pipeline, refl, ctl.GetDisassemblyTargets(True)[0])
        session = DebugSession(event_id, target, trace, refl, disassembly)
        while states := ctl.ContinueDebug(trace.debugger):
            for state in states:
                session.record(state)
    finally:
        ctl.FreeTrace(trace)
    replay.debug = session
    return session.summary()


@rpc
def debug_steps(start=1, count=50, line=None, disassembly_line=None, watch=(), events_only=False):
    session = debug_session()
    watched = set(watch)
    rows = []
    step = max(start, 0)
    while step < len(session.steps) and len(rows) < count:
        k, step = step, step + 1
        _, events, callstack, changes = session.steps[k]
        instruction = session.executed(k)
        location = session.step_location(k)
        if line is not None and location.get("source", "").rpartition(":")[2] != str(line):
            continue
        if disassembly_line is not None and location.get("disassembly_line") != disassembly_line:
            continue
        if events_only and not events:
            continue
        names = session.source_names(instruction) if instruction is not None else {}
        shown = []
        for register, value in changes:
            sources = sorted(names.get(register, ()))
            if watched and register not in watched and not watched.intersection(sources):
                continue
            entry = {"register": register}
            if sources:
                entry["source"] = sources
            entry["value"] = register_value(value) if value is not None else "<out of scope>"
            shown.append(entry)
        if watched and not shown:
            continue
        row = {"step": k, **location}
        if callstack:
            row["function"] = callstack[-1]
        if events:
            row["events"] = events
        row["changes"] = shown
        rows.append(row)
    out = {"total_steps": len(session.steps), "steps": rows}
    if step < len(session.steps):
        out["next_start"] = step
    return out


@rpc
def debug_variables(step=None, names=(), include_registers=False):
    session = debug_session()
    step = session.check_step(step)
    registers = session.registers_at(step)
    instruction, _, callstack, _ = session.steps[step]
    wanted = set(names)
    variables = session.values([m for m in session.in_scope(instruction) if not wanted or m[0] in wanted],
                               registers)
    out = {"step": step, "next": session.location(instruction), "callstack": list(callstack),
           "variables": variables}
    if include_registers or not variables:
        out["registers"] = {name: register_value(node) for name, node in registers.items()
                            if not wanted or name in wanted}
    return out


@rpc
def debug_variable_history(name, start=0, limit=100):
    session = debug_session()
    registers = dict(session.initial)
    history = []
    known = False
    for k, (next_instruction, _, _, changes) in enumerate(session.steps):
        session.apply(registers, k)
        if len(history) >= limit:
            break
        if k < start:
            continue
        changed = {register for register, _ in changes}
        mappings = [m for m in session.in_scope(next_instruction) if m[0] == name]
        if mappings:
            known = True
            for mapping in mappings:
                if changed.intersection(register_base(ref[0]) for ref in mapping[4]):
                    var = session.evaluate(mapping, registers)
                    value = var["value"] if var else "<out of scope>"
                    history.append({"step": k, **session.step_location(k), "value": value})
        elif name in registers:
            known = True
            if name in changed:
                history.append({"step": k, **session.step_location(k), "value": register_value(registers[name])})
    if not known:
        in_scope = sorted({m[0] for k in session.locations for m in session.in_scope(k)})
        raise RequestError(f"'{name}' is neither a source variable nor a register; source variables: {in_scope}")
    return {"name": name, "changes": history}


# ---- diagnostics ------------------------------------------------------------


@rpc
def get_debug_messages(min_severity="info", limit=200):
    order = ["High", "Medium", "Low", "Info"]
    cutoff = order.index(parse_enum(rd.MessageSeverity, min_severity, "severity").name)
    messages = [m for m in replay.ctl.GetDebugMessages() if order.index(ename(m.severity)) <= cutoff]
    return {
        "total": len(messages),
        "messages": [
            {"event_id": m.eventId, "severity": ename(m.severity), "category": ename(m.category),
             "source": ename(m.source), "description": m.description}
            for m in messages[:limit]
        ],
    }


def counter_value(desc, value):
    if ename(desc.resultType) == "Float":
        return value.d if desc.resultByteWidth == 8 else value.f
    return value.u64 if desc.resultByteWidth == 8 else value.u32


def fetch(counters):
    """Per-event values for the given counters: {event_id: [value per counter]}."""
    ctl = replay.ctl
    descriptions = [ctl.DescribeCounter(c) for c in counters]
    index = {int(c): i for i, c in enumerate(counters)}
    values = {}
    for result in ctl.FetchCounters(counters):
        i = index[int(result.counter)]
        values.setdefault(result.eventId, [None] * len(counters))[i] = counter_value(descriptions[i], result.value)
    # Fetching counters replays the whole frame, so re-select the current event.
    refresh()
    return values


def action_name(event_id):
    action = replay.by_event.get(event_id)
    return replay.name(action) if action else None


@rpc
def list_counters(name_filter=None):
    ctl = replay.ctl
    needle = name_filter.lower() if name_filter else None
    counters = []
    for counter in ctl.EnumerateCounters():
        desc = ctl.DescribeCounter(counter)
        if needle and needle not in desc.name.lower() and needle not in desc.category.lower():
            continue
        counters.append({"name": desc.name, "category": desc.category, "unit": ename(desc.unit),
                         "description": desc.description})
    return {"counters": counters}


@rpc
def fetch_counters(names, start_event=None, end_event=None, sort_by=None, limit=100):
    ctl = replay.ctl
    available = {ctl.DescribeCounter(c).name.lower(): c for c in ctl.EnumerateCounters()}
    missing = [n for n in names if n.lower() not in available]
    if missing:
        raise RequestError(f"unknown counters {missing}; list_counters shows what this GPU offers")
    counters = [available[n.lower()] for n in names]
    rows = [
        {"event_id": eid, "action": action_name(eid), **dict(zip(names, values, strict=True))}
        for eid, values in fetch(counters).items()
        if (start_event is None or eid >= start_event) and (end_event is None or eid <= end_event)
    ]
    if sort_by is not None:
        if sort_by not in names:
            raise RequestError(f"sort_by must be one of the fetched counters {names}")
        rows.sort(key=lambda row: row[sort_by] or 0, reverse=True)
    units = {n: ename(ctl.DescribeCounter(c).unit) for n, c in zip(names, counters, strict=True)}
    return {"units": units, "total_events": len(rows), "events": rows[:limit]}


@rpc
def gpu_timings(top=30):
    counter = rd.GPUCounter.EventGPUDuration
    if counter not in replay.ctl.EnumerateCounters():
        raise RequestError("the replay device does not report per-event GPU durations")
    timings = sorted(((values[0], eid) for eid, values in fetch([counter]).items()), reverse=True)
    return {
        "total_ms": sum(t for t, _ in timings) * 1000,
        "events": len(timings),
        "slowest": [{"event_id": eid, "ms": t * 1000, "action": action_name(eid)} for t, eid in timings[:top]],
    }


@rpc
def execute_python(code):
    namespace = {"rd": rd, "controller": replay.ctl, "capture": replay.cap, "sdfile": replay.sdfile,
                 "resource": replay.rid, "result": None}
    stdout = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout):
            exec(compile(code, "<execute_python>", "exec"), namespace)
    finally:
        # The script may have moved the replay to another event.
        replay.event = None
    result = namespace["result"]
    try:
        json.dumps(result)
    except TypeError:
        result = repr(result)
    return {"stdout": stdout.getvalue(), "result": result}


# ---- capturing --------------------------------------------------------------


def collect_captures(target, num_frames, frame, delay_seconds, timeout_seconds):
    """Request captures from a connected target and wait until they are written.

    The request goes out as soon as the program reports a graphics API, either
    immediately for a program that is already rendering or on its RegisterAPI message.
    """
    api = target.GetAPI() or None
    trigger_at = None
    captures = []

    def schedule():
        nonlocal trigger_at
        if frame is None:
            trigger_at = time.monotonic() + delay_seconds
        else:
            target.QueueCapture(frame, num_frames)

    if api:
        schedule()
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        msg = target.ReceiveMessage(None)
        kind = msg.type
        if kind == rd.TargetControlMessageType.Disconnected:
            return api, captures, "program exited"
        if kind == rd.TargetControlMessageType.RegisterAPI and api is None:
            api = msg.apiUse.name
            schedule()
        elif kind == rd.TargetControlMessageType.NewCapture:
            new = msg.newCapture
            captures.append({"path": new.path, "frame": new.frameNumber, "api": new.api, "bytes": new.byteSize})
            if len(captures) == num_frames:
                return api, captures, "captured"
        elif kind == rd.TargetControlMessageType.Busy:
            raise RequestError(f"program is already connected to {msg.busy.clientName}; retry with force")
        if trigger_at is not None and time.monotonic() >= trigger_at:
            target.TriggerCapture(num_frames)
            trigger_at = None
        if kind == rd.TargetControlMessageType.Noop:
            time.sleep(0.05)
    return api, captures, "timed out"


@rpc
def capture(executable, args="", working_dir="", env=None, capture_template="", num_frames=1,
            frame=None, delay_seconds=3.0, timeout_seconds=60.0, keep_running=False, options=None):
    opts = rd.CaptureOptions()
    for key, value in (options or {}).items():
        if not hasattr(opts, key):
            raise RequestError(f"unknown capture option '{key}'")
        setattr(opts, key, value)
    env_mods = []
    for name, value in (env or {}).items():
        mod = rd.EnvironmentModification()
        mod.name, mod.value, mod.mod, mod.sep = name, value, rd.EnvMod.Set, rd.EnvSep.NoSep
        env_mods.append(mod)

    launched = rd.ExecuteAndInject(executable, working_dir, args, env_mods, capture_template, opts, False)
    if not launched.result.OK():
        raise RequestError(f"failed to launch {executable}: {launched.result.Message()}")
    target = rd.CreateTargetControl("", launched.ident, "renderdoc-mcp", True)
    if target is None:
        raise RequestError(f"launched {executable} but could not connect to it")

    pid = target.GetPID()
    try:
        api, captures, stopped = collect_captures(target, num_frames, frame, delay_seconds, timeout_seconds)
    finally:
        target.Shutdown()
        if not keep_running and pid:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGTERM)
    return {"pid": pid, "ident": launched.ident, "api": api, "captures": captures, "stopped": stopped,
            "still_running": keep_running}


def reported_api(target, wait_seconds=0.5):
    """The graphics API a freshly connected target announces, if it has one yet."""
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        msg = target.ReceiveMessage(None)
        if msg.type == rd.TargetControlMessageType.RegisterAPI:
            return msg.apiUse.name
        if msg.type == rd.TargetControlMessageType.Noop:
            time.sleep(0.02)
    return target.GetAPI() or None


@rpc
def list_capture_targets():
    targets = []
    ident = rd.EnumerateRemoteTargets("", 0)
    while ident:
        # Without forcing, connecting does not disturb a client that is already attached.
        target = rd.CreateTargetControl("", ident, "renderdoc-mcp", False)
        entry = {"ident": ident}
        if target is None:
            entry["status"] = "unreachable"
        else:
            entry.update(program=target.GetTarget(), pid=target.GetPID(), api=reported_api(target))
            busy = target.GetBusyClient()
            if busy:
                entry["connected_client"] = busy
            target.Shutdown()
        targets.append(entry)
        ident = rd.EnumerateRemoteTargets("", ident)
    return {"targets": targets}


def process_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@rpc
def capture_running(ident, num_frames=1, frame=None, delay_seconds=0.0, timeout_seconds=30.0, force=False):
    # A target serves one client at a time and notices a previous client leaving only
    # after a short delay, so a connection made right after another one can be dropped.
    for _ in range(5):
        target = rd.CreateTargetControl("", ident, "renderdoc-mcp", force)
        if target is None:
            raise RequestError(f"no RenderDoc target is listening on ident {ident}")
        try:
            if not target.Connected():
                raise RequestError(f"target {ident} is connected to {target.GetBusyClient()}; retry with force")
            pid = target.GetPID()
            api, captures, stopped = collect_captures(target, num_frames, frame, delay_seconds, timeout_seconds)
        finally:
            target.Shutdown()
        if captures or api or not process_alive(pid):
            break
        time.sleep(0.5)
    return {"pid": pid, "ident": ident, "api": api, "captures": captures, "stopped": stopped}


# ---- transport --------------------------------------------------------------


def serve():
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(os.environ["RENDERDOC_MCP_SOCKET"])
    stream = sock.makefile("rwb")

    def send(message):
        stream.write(json.dumps(message).encode() + b"\n")
        stream.flush()

    send({"ready": True})
    for line in stream:
        request = json.loads(line)
        reply = {"id": request["id"]}
        handler = HANDLERS.get(request["method"])
        try:
            if handler is None:
                raise RequestError(f"unknown method {request['method']}")
            reply["result"] = handler(**request["params"])
        except RequestError as exc:
            reply["error"] = str(exc)
        except Exception as exc:
            reply["error"] = f"{type(exc).__name__}: {exc}"
            reply["traceback"] = traceback.format_exc()
        send(reply)
    replay.close()


try:
    serve()
except Exception:
    traceback.print_exc()
finally:
    # Exit before qrenderdoc goes on to open its main window.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
