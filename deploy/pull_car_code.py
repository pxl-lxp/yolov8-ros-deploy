"""把车端 ~/yolo 整个目录拉回本地做备份（逐文件校验字节数）。

用法:
    set CAR_HOST=192.168.1.50
    set CAR_SSH_PASS=你的密码
    python pull_car_code.py [本地目录]
"""
import os, posixpath, sys
import paramiko

HOST = os.environ.get("CAR_HOST")
PWD = os.environ.get("CAR_SSH_PASS")
if not HOST or not PWD:
    sys.exit("请先设置 CAR_HOST / CAR_SSH_PASS 环境变量")
REMOTE = os.environ.get("CAR_REMOTE_DIR", "/home/wheeltec/yolo")
LOCAL = sys.argv[1] if len(sys.argv) > 1 else "./car_backup"
USER = os.environ.get("CAR_SSH_USER", "wheeltec")

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, 22, USER, PWD, look_for_keys=False, allow_agent=False)
sftp = c.open_sftp()

items = sftp.listdir_attr(REMOTE)
os.makedirs(LOCAL, exist_ok=True)
rows, fails = [], []
for a in sorted(items, key=lambda x: x.filename):
    if not hasattr(a, "st_size"):  # directory
        continue
    rp = posixpath.join(REMOTE, a.filename)
    lp = os.path.join(LOCAL, a.filename)
    try:
        sftp.get(rp, lp)
        rows.append((a.filename, a.st_size))
    except Exception as e:
        fails.append((a.filename, str(e)))

sftp.close(); c.close()

print(f"{'file':45s} {'remote_B':>10s} {'local_B':>10s}")
ok = True
for name, size in rows:
    ls = os.path.getsize(os.path.join(LOCAL, name))
    flag = "" if ls == size else "  <-- SIZE MISMATCH"
    if ls != size: ok = False
    print(f"{name:45s} {size:10d} {ls:10d}{flag}")
print("TOTAL files:", len(rows), "| all match:", ok)
if fails:
    print("SKIPPED (unreadable/pseudo):")
    for n, e in fails:
        print("   ", n, "->", e)
