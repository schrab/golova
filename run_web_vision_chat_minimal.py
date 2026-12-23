#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Minimal Web Vision Chat — web UI + live camera feed + periodic VLM queries.

No audio (mic/STT/TTS), no Reachy, no face tracking.
The VLM server must already be running (e.g., cosmos-llama.service on port 8090).
"""

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from app.camera import Camera
from app.llm import LLM
from app.web import Broadcaster, start_web_server


def frame_broadcast(cam, broadcaster, fps=10.0):
    """Stream the latest camera frame to WebSocket clients at ui_fps."""
    interval = 1.0 / fps
    while cam.health_check():
        b64 = cam.read_live()
        if b64:
            broadcaster.send({"type": "frame", "data": b64})
        time.sleep(interval)


def vlm_query_loop(llm, broadcaster, cam, interval=20.0,
                   prompt="Describe the current scene in one or two sentences."):
    """Periodically capture the latest frame and ask the VLM about it."""
    while True:
        time.sleep(interval)
        frame = cam.read_live()
        if not frame:
            continue
        t0 = time.perf_counter()
        ttft = None
        full = ""
        try:
            for content, meta in llm.generate_stream(prompt, images_b64=[frame]):
                if content:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    full += content
            elapsed = time.perf_counter() - t0
            if full.strip():
                broadcaster.send({"type": "token", "text": full})
            broadcaster.send({
                "type": "done",
                "ttft": round(ttft, 2) if ttft else None,
                "vlm_time": round(elapsed, 2),
                "tokens": len(full.split()),
            })
        except Exception as e:
            print(f"VLM query error: {e}")


def main():
    ap = argparse.ArgumentParser(description="Minimal Web Vision Chat")
    ap.add_argument("--port", type=int, default=8091,
                    help="Web server port (default 8091; VLM server is on 8090)")
    ap.add_argument("--interval", type=float, default=20.0,
                    help="Seconds between VLM queries")
    ap.add_argument("--base-url", default="http://127.0.0.1:8090")
    args = ap.parse_args()

    cam = Camera(device=0, width=640, height=480, jpeg_quality=70)
    if not cam.start():
        print("Camera not available")
        sys.exit(1)

    llm = LLM(
        model="",
        base_url=args.base_url,
        backend="openai",
        max_tokens=512,
        temperature=0.7,
        timeout=120.0,
        system_prompt=(
            "You are a vision assistant on an NVIDIA Jetson device with a live camera. "
            "Answer in one to two sentences. Be direct and concise."
        ),
    )
    if not llm.load():
        print("LLM connection failed")
        sys.exit(1)

    broadcaster = Broadcaster()
    start_web_server(broadcaster, host="0.0.0.0", port=args.port)
    time.sleep(0.5)
    broadcaster.send({
        "type": "info",
        "models": {"vlm": llm.model},
        "platform": "Cosmos-Reason2 minimal Web Vision Chat",
        "config": {},
    })

    threading.Thread(
        target=frame_broadcast,
        args=(cam, broadcaster),
        daemon=True,
        name="frame-broadcaster",
    ).start()
    vlm_query_loop(llm, broadcaster, cam, interval=args.interval)

if __name__ == "__main__":
    main()
