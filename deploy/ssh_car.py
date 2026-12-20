#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Tiny SSH runner for the WheelTec car (no interactive password prompt).

Usage:
    python ssh_car.py "command to run on the car"
    python ssh_car.py -f local_script.sh          # upload & run a local script
    python ssh_car.py -p 25 "sleep 25; do_something"

Required env:
    CAR_HOST     车端 IP（必填，例如 192.168.1.50，按你实际网段填）
    CAR_SSH_PASS 车端登录密码（必填，不写进代码）
Optional env:
    CAR_SSH_USER 登录用户名，默认 wheeltec
"""
import os
import sys
import time

import paramiko

HOST = os.environ.get("CAR_HOST")
USER = os.environ.get("CAR_SSH_USER", "wheeltec")
PASS = os.environ.get("CAR_SSH_PASS")

if not HOST or not PASS:
    sys.exit("请先设置环境变量 CAR_HOST / CAR_SSH_PASS（不要把密码写进代码）：\n"
             "  export CAR_HOST=192.168.1.50\n"
             "  export CAR_SSH_PASS=你的密码")


def connect():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=22, username=USER, password=PASS,
              timeout=10, banner_timeout=20, auth_timeout=20,
              look_for_keys=False, allow_agent=False)
    return c


def run(cmd, timeout=120):
    c = connect()
    chan = c.get_transport().open_session()
    chan.settimeout(timeout)
    chan.exec_command(cmd)
    out, err = b"", b""
    buf = b""
    t0 = time.time()
    while True:
        if chan.recv_ready():
            data = chan.recv(65536)
            if not data:
                break
            sys.stdout.write(data.decode("utf-8", "replace"))
            sys.stdout.flush()
            buf += data
        if chan.recv_stderr_ready():
            data = chan.recv_stderr(65536)
            if data:
                sys.stderr.write(data.decode("utf-8", "replace"))
                sys.stderr.flush()
        if chan.exit_status_ready() and not chan.recv_ready() and not chan.recv_stderr_ready():
            break
        if time.time() - t0 > timeout:
            sys.stderr.write("\n[ssh_car] timeout %ss, aborting read\n" % timeout)
            break
        time.sleep(0.05)
    code = chan.recv_exit_status()
    c.close()
    return code


def main():
    args = sys.argv[1:]
    timeout = 120
    upload = None
    if args and args[0] == "-p":
        timeout = int(args[1])
        args = args[2:]
    if args and args[0] == "-f":
        upload = args[1]
        cmd = "bash ~/" + os.path.basename(upload)
    else:
        cmd = " ".join(args)
    if upload:
        c = connect()
        sftp = c.open_sftp()
        sftp.put(upload, "/home/%s/%s" % (USER, os.path.basename(upload)))
        sftp.close()
        c.close()
    print("[ssh_car] %s$ %s" % (USER, cmd))
    sys.exit(run(cmd, timeout))


if __name__ == "__main__":
    main()
