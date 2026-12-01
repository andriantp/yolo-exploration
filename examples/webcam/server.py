import argparse
import asyncio
import logging
import ssl

from pathlib import Path

from aiohttp import web
from aiortc import (
    RTCConfiguration,
    RTCPeerConnection,
    RTCSessionDescription,
    VideoStreamTrack,
)
from av import VideoFrame
from ultralytics import YOLO

from aiortc.contrib.media import MediaRelay

relay = MediaRelay()
log = logging.getLogger("webcam")

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
# models/ lives at the project root (two levels up from examples/webcam/)
DEFAULT_MODEL = ROOT.parents[1] / "models" / "yolo11s.pt"

model = None  # loaded in __main__ so --model can override it
pcs = set()


class YOLOVideoTrack(VideoStreamTrack):
    def __init__(self, track):
        super().__init__()
        self.track = track

    async def recv(self):
        frame = await self.track.recv()

        # Convert frame to OpenCV image
        image = frame.to_ndarray(format="bgr24")

        # Run YOLO inference without blocking the event loop
        results = await asyncio.to_thread(
            model.predict,
            image,
            conf=0.5,
            verbose=False,
        )

        # Draw detection results
        annotated = results[0].plot()

        # Convert back to video frame
        new_frame = VideoFrame.from_ndarray(
            annotated,
            format="bgr24",
        )

        new_frame.pts = frame.pts
        new_frame.time_base = frame.time_base

        return new_frame

async def index(request):
    return web.FileResponse(STATIC_DIR / "index.html")


async def offer(request):
    params = await request.json()

    offer = RTCSessionDescription(
        sdp=params["sdp"],
        type=params["type"],
    )

    # No STUN: local/LAN use only needs host candidates, and aiortc's default
    # Google STUN lookup adds ~5s before /offer can answer.
    pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    pcs.add(pc)
    log.info("offer received from %s", request.remote)

    @pc.on("track")
    def on_track(track):
        log.info("track received: %s", track.kind)
        if track.kind == "video":
            video_track = relay.subscribe(
                track,
                buffered=False,
            )
            pc.addTrack(YOLOVideoTrack(video_track))

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        log.info("connection state: %s", pc.connectionState)
        if pc.connectionState in ("failed", "closed"):
            await pc.close()
            pcs.discard(pc)

    await pc.setRemoteDescription(offer)

    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return web.json_response({
        "sdp": pc.localDescription.sdp,
        "type": pc.localDescription.type,
    })

async def on_shutdown(app):
    await asyncio.gather(
        *(pc.close() for pc in pcs)
    )
    pcs.clear()


app = web.Application()
app.router.add_get("/", index)
app.router.add_post("/offer", offer)
app.on_shutdown.append(on_shutdown)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="YOLO Server"
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Server host (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8085,
        help="Server port (default: 8085)",
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help=f"Path to YOLO weights (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--cert-file",
        help="SSL certificate (needed for camera access from non-localhost)",
    )
    parser.add_argument(
        "--key-file",
        help="SSL private key",
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("aioice").setLevel(logging.WARNING)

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

