import subprocess, os, sys
print("PATH", os.environ.get("PATH","")[:200])
print("which ninja:", subprocess.run(["which","ninja"],capture_output=True,text=True).stdout.strip())
r = subprocess.run(["ninja","--version"],capture_output=True,text=True)
print("ninja rc:", r.returncode, "out:", r.stdout.strip(), "err:", r.stderr.strip())
r2 = subprocess.run(["ninja","-v"],capture_output=True,text=True)
print("ninja -v rc:", r2.returncode, "out:", r2.stdout.strip()[:200], "err:", r2.stderr.strip()[:200])
