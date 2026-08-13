"""
HTTP routes for COCO Tools, registered as a side effect of importing the pack.

One route so far: the Auto frame range button on CoCo Load EXR Sequence asks
what frames a pattern actually has on disk. It only ever reads file *names* --
one directory enumeration inside find_sequence_frames -- and answers with
numbers, never with paths.

main.py builds server.PromptServer(loop) before nodes.init_extra_nodes() and
only calls add_routes() afterwards, so decorating at import time is the window
ComfyUI intends.

The try/except around the import, and around the decorator with it, is where
this file departs from every neighbouring pack -- none of them guards, because
none of them has a test suite that runs outside ComfyUI. Ours does: 'server' is
a ComfyUI root module and is absent from the venv, so tests/ takes the except
branch and the pack stays importable with no route registered.
"""

try:
    from server import PromptServer
    from aiohttp import web
except ImportError:                 # outside ComfyUI -- where tests/ runs
    PromptServer = None
    web = None

from .utils.frame_range import scan_frame_range

__all__ = ["scan_frame_range"]


if PromptServer is not None and getattr(PromptServer, "instance", None) is not None:

    @PromptServer.instance.routes.post("/cocotools/frame_range")
    async def cocotools_frame_range(request):
        """Answer {ok, message, count, first, last, gaps, ...} for a pattern.

        Always HTTP 200: the client branches on 'ok', so a bad path reads as a
        sentence on the node rather than as a failed request in the network
        tab. scan_frame_range never raises, which is what makes that hold.
        """
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"ok": False, "message": "Invalid request."})

        if not isinstance(data, dict):
            return web.json_response({"ok": False, "message": "Invalid request."})

        return web.json_response(scan_frame_range(data.get("sequence_path", "")))
