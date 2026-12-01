import argparse
import asyncio
import logging
import ssl

from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import aiohttp
from aiohttp import web
from aiortc import (
    RTCConfiguration,
    RTCPeerConnection,
    RTCSessionDescription,
    VideoStreamTrack,
)
from aiortc.contrib.media import MediaPlayer, MediaRelay
from aiortc.mediastreams import MediaStreamError
from av import VideoFrame
from ultralytics import YOLO

relay = MediaRelay()
log = logging.getLogger("go2rtc")

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
# models/ lives at the project root (two levels up from examples/go2rtc/)
DEFAULT_MODEL = ROOT.parents[1] / "models" / "yolo11s.pt"

# Set in __main__ from CLI args
model = None
mode = None        # "rtsp" or "webrtc"
source_url = None  # the URL that is actually opened

pcs = set()

# One shared pipeline: a single connection to go2rtc and a single YOLO track,
# relayed to every viewer.
pipeline = None  # {"track": YOLOVideoTrack, "close": coroutine fn}
pipeline_lock = asyncio.Lock()


class YOLOVideoTrack(VideoStreamTrack):
    def __init__(self, track):
        super().__init__()
        self.track = track

    async def recv(self):
        try:
            frame = await self.track.recv()
        except MediaStreamError:
            # Source ended (go2rtc disconnected / stream stopped): mark this
            # track ended so the next viewer triggers a fresh connection.
            log.warning("source ended")
            self.stop()
            raise

        image = frame.to_ndarray(format="bgr24")

        # Run YOLO inference without blocking the event loop
        results = await asyncio.to_thread(
            model.predict,
            image,
            conf=0.5,
            verbose=False,
        )

        annotated = results[0].plot()

        new_frame = VideoFrame.from_ndarray(annotated, format="bgr24")
        new_frame.pts = frame.pts
        new_frame.time_base = frame.time_base

        return new_frame


def to_webrtc_api_url(url):
    """Accept any go2rtc link with ?src=<name> (e.g. stream.html?src=cam&mode=webrtc
    or api/webrtc?src=cam) and return its WebRTC API endpoint."""
    u = urlparse(url)
    src = parse_qs(u.query).get("src", [None])[0]
    if not src:
        raise SystemExit(f"WebRTC URL must contain ?src=<stream name>: {url}")
    return f"{u.scheme}://{u.netloc}/api/webrtc?src={quote(src)}"


async def open_rtsp(url):
    log.info("opening RTSP source %s", url)
    # TCP avoids UDP packet loss / firewall issues with RTSP.
    # MediaPlayer blocks while connecting, so run it in a thread.
    player = await asyncio.to_thread(
        MediaPlayer, url, options={"rtsp_transport": "tcp"}
    )
    if player.video is None:
        raise RuntimeError(f"RTSP source has no video stream: {url}")

    async def close():
        player.video.stop()

    return player.video, close


async def open_webrtc(url):
    """Pull the stream from go2rtc over WebRTC (server acts as the client)."""
    log.info("opening WebRTC source %s", url)

    pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    got_track = asyncio.get_running_loop().create_future()

    @pc.on("track")
    def on_track(track):
        if track.kind == "video" and not got_track.done():
            got_track.set_result(track)

    @pc.on("connectionstatechange")
    async def on_state():
        log.info("go2rtc WebRTC state: %s", pc.connectionState)
        if pc.connectionState == "failed":
            await pc.close()

    pc.addTransceiver("video", direction="recvonly")
    # aiortc gathers all ICE candidates during setLocalDescription
    await pc.setLocalDescription(await pc.createOffer())

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                url,
                data=pc.localDescription.sdp,
                headers={"Content-Type": "application/sdp"},
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                body = await resp.text()
                if resp.status >= 300:
                    raise RuntimeError(f"go2rtc HTTP {resp.status}: {body.strip()}")

        # go2rtc answers raw SDP to a raw SDP offer; accept JSON too just in case
        if body.lstrip().startswith("{"):
            import json
            body = json.loads(body)["sdp"]

        await pc.setRemoteDescription(RTCSessionDescription(sdp=body, type="answer"))
        try:
            track = await asyncio.wait_for(got_track, 10)
        except asyncio.TimeoutError:
            raise RuntimeError(
                "go2rtc sent no video track within 10s "
                "(stream offline, or codec not supported over WebRTC, e.g. H265)"
            ) from None
    except Exception:
        await pc.close()
        raise

    async def close():
        await pc.close()

    return track, close


async def get_yolo_track():
    global pipeline
    async with pipeline_lock:
        if pipeline is not None and pipeline["track"].readyState != "ended":
            return pipeline["track"]

        if pipeline is not None:
            await pipeline["close"]()
            pipeline = None

        opener = open_rtsp if mode == "rtsp" else open_webrtc
        source_track, close = await opener(source_url)
        # buffered=False keeps only the latest frame, so slow inference
        # drops stale frames instead of building up latency
        track = YOLOVideoTrack(relay.subscribe(source_track, buffered=False))
        pipeline = {"track": track, "close": close}
        return track


async def index(request):
    return web.FileResponse(STATIC_DIR / "index.html")


async def offer(request):
    params = await request.json()

    offer = RTCSessionDescription(
        sdp=params["sdp"],
        type=params["type"],
    )

    try:
        track = await get_yolo_track()
    except Exception as e:
        log.exception("failed to open %s source", mode)
        return web.Response(status=502, text=f"Cannot open {mode} source: {e}")

    # No STUN: local/LAN use only needs host candidates, and aiortc's default
    # Google STUN lookup adds ~5s before /offer can answer.
    pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    pcs.add(pc)
    log.info("offer received from %s", request.remote)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        log.info("connection state: %s", pc.connectionState)
        if pc.connectionState in ("failed", "closed"):
            await pc.close()
            pcs.discard(pc)

    await pc.setRemoteDescription(offer)

    # Each viewer gets its own relay of the shared annotated stream
    pc.addTrack(relay.subscribe(track, buffered=False))

    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return web.json_response({
        "sdp": pc.localDescription.sdp,
        "type": pc.localDescription.type,
    })


async def on_shutdown(app):
    await asyncio.gather(*(pc.close() for pc in pcs))
    pcs.clear()
    if pipeline is not None:
        await pipeline["close"]()


app = web.Application()
app.router.add_get("/", index)
app.router.add_post("/offer", offer)
app.on_shutdown.append(on_shutdown)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="YOLO WebRTC Server (go2rtc source)",
        epilog=(
            "examples:\n"
            "  %(prog)s rtsp rtsp://<go2rtc-host>:port/<stream>\n"
            "  %(prog)s webrtc 'http://<go2rtc-host>:port/stream.html?src=<stream>&mode=webrtc'"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "mode",
        choices=["rtsp", "webrtc"],
        help="How to pull the stream from go2rtc",
    )
    parser.add_argument(
        "url",
        help="rtsp://host:8554/<stream>  or  any go2rtc http link with ?src=<stream>",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Server host (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8086,
        help="Server port (default: 8086)",
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help=f"Path to YOLO weights (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--cert-file",
        help="SSL certificate (optional, for HTTPS)",
    )
    parser.add_argument(
        "--key-file",
        help="SSL private key",
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("aioice").setLevel(logging.WARNING)

    mode = args.mode
    if mode == "rtsp":
        if not args.url.startswith("rtsp://"):
            raise SystemExit(f"rtsp mode needs an rtsp:// URL, got: {args.url}")
        source_url = args.url
    else:
        source_url = to_webrtc_api_url(args.url)

    log.info("source (%s): %s", mode, source_url)
    model = YOLO(args.model)

    ssl_context = None
    if args.cert_file:
        ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_context.load_cert_chain(args.cert_file, args.key_file)

    web.run_app(
        app,
        host=args.host,
        port=args.port,
        ssl_context=ssl_context,
    )
