import asyncio
import json
import logging
from typing import Any

from aiohttp import web

from aion.pipeline import AionPipeline

logger = logging.getLogger(__name__)

ROUTES = web.RouteTableDef()


def create_app(pipeline: AionPipeline) -> web.Application:
    app = web.Application()
    app["pipeline"] = pipeline
    app.add_routes(ROUTES)
    return app


@ROUTES.get("/health")
async def health(_request: web.Request) -> web.Response:
    return web.json_response({"status": "ok"})


@ROUTES.get("/status")
async def status(request: web.Request) -> web.Response:
    pipeline: AionPipeline = request.app["pipeline"]
    return web.json_response({
        "running": pipeline._running,
        "paused": pipeline._paused,
        "language": pipeline.config.language,
        "wake_word": pipeline.config.wake_word,
    })


@ROUTES.post("/process")
async def process(request: web.Request) -> web.Response:
    pipeline: AionPipeline = request.app["pipeline"]
    try:
        body = await request.json()
    except (json.JSONDecodeError, Exception) as e:
        return web.json_response({"success": False, "error": f"Invalid JSON: {e}"}, status=400)

    text = body.get("text", "").strip()
    if not text:
        return web.json_response({"success": False, "error": "Missing 'text' field"}, status=400)

    lang = body.get("language", pipeline.config.language)
    loop = asyncio.get_event_loop()

    intent = pipeline.nlu.parse(text, lang)
    if intent.action != "unknown":
        response = pipeline._execute_intent(intent, lang)
    else:
        response = await pipeline._llm_process(text, lang)

    return web.json_response({
        "success": True,
        "response": response,
        "intent": {
            "action": intent.action,
            "device": intent.device,
            "room": intent.room,
            "confidence": intent.confidence,
        },
        "language": lang,
    })


@ROUTES.post("/wake")
async def wake(request: web.Request) -> web.Response:
    pipeline: AionPipeline = request.app["pipeline"]
    if not pipeline._running or pipeline._paused:
        return web.json_response({"success": False, "error": "Pipeline not running"}, status=503)
    asyncio.create_task(pipeline._on_wake_detected())
    return web.json_response({"success": True})


@ROUTES.post("/speak")
async def speak(request: web.Request) -> web.Response:
    pipeline: AionPipeline = request.app["pipeline"]
    try:
        body = await request.json()
    except (json.JSONDecodeError, Exception) as e:
        return web.json_response({"success": False, "error": f"Invalid JSON: {e}"}, status=400)

    text = body.get("text", "").strip()
    if not text:
        return web.json_response({"success": False, "error": "Missing 'text' field"}, status=400)

    lang = body.get("language", pipeline.config.language)
    await pipeline._speak_and_log(text, lang)
    return web.json_response({"success": True})


@ROUTES.post("/pause")
async def pause(request: web.Request) -> web.Response:
    pipeline: AionPipeline = request.app["pipeline"]
    pipeline.pause()
    return web.json_response({"success": True})


@ROUTES.post("/resume")
async def resume(request: web.Request) -> web.Response:
    pipeline: AionPipeline = request.app["pipeline"]
    pipeline.resume()
    return web.json_response({"success": True})


async def start_server(pipeline: AionPipeline, host: str = "127.0.0.1", port: int = 9876) -> web.AppRunner:
    app = create_app(pipeline)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    await site.start()
    logger.info("Aion REST API listening on %s:%s", host, port)
    return runner
