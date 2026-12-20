#!/usr/bin/env python
"""Grab one JPEG frame from the node's MJPEG server (run on the car)."""
import socket
import sys

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
out = sys.argv[2] if len(sys.argv) > 2 else "/home/wheeltec/yolo/frame.jpg"

s = socket.create_connection(("127.0.0.1", port), timeout=5)
s.sendall(b"GET /stream HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n")
buf = b""
while True:
    d = s.recv(65536)
    if not d:
        break
    buf += d
    a = buf.find(b"\xff\xd8")
    b = buf.find(b"\xff\xd9", a + 2)
    if a >= 0 and b > 0:
        open(out, "wb").write(buf[a:b + 2])
        print("saved %s (%d bytes)" % (out, b + 2 - a))
        break
s.close()
