"""Starts a real host and worker on this machine, and checks that they start, recover and
stop, together with the rpc-server that the worker runs. Usage: run.py TARGET_DIRECTORY"""

import json
import pathlib
import signal
import subprocess
import sys
import tempfile
import time

WINDOWS = sys.platform == "win32"
SUFFIX = ".exe" if WINDOWS else ""
TARGET = pathlib.Path(sys.argv[1]).resolve()
HOST, WORKER = (str(TARGET / f"dmp-{role}{SUFFIX}") for role in ("host", "worker"))
WORK = pathlib.Path(tempfile.mkdtemp())
RPC_SERVER = str(WORK / f"fake-rpc-server{SUFFIX}")
running = []


class Program:
    def __init__(self, name, *command):
        self.name = name
        self.log = WORK / f"{name}.log"
        # A process group of its own lets Windows interrupt it without interrupting us.
        options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else {}
        with open(self.log, "wb") as log:
            self.process = subprocess.Popen(command, stdout=log, stderr=log, **options)
        running.append(self)

    def output(self):
        return self.log.read_text(errors="replace")

    def wait_for(self, text, times=1):
        for _ in range(200):
            if self.output().count(text) >= times:
                return
            if self.process.poll() is not None:
                break
            time.sleep(0.1)
        raise AssertionError(f"{self.name} did not print {text!r} {times}x")

    def interrupt(self):
        self.process.send_signal(signal.CTRL_BREAK_EVENT if WINDOWS else signal.SIGINT)
        code = self.process.wait(timeout=10)
        assert code == 0, f"{self.name} exited with {code}"


def rpc_servers():
    """Process ids of the running stand-ins, which have a name of their own."""
    if WINDOWS:
        command = ["tasklist", "/fo", "csv", "/nh", "/fi", "imagename eq fake-rpc-server.exe"]
        lines = subprocess.run(command, capture_output=True, text=True).stdout.splitlines()
        return [int(line.split('","')[1]) for line in lines if line.startswith('"fake')]
    found = subprocess.run(["pgrep", "-f", f"^{RPC_SERVER}"], capture_output=True, text=True)
    return [int(line) for line in found.stdout.split()]


def kill(pid):
    command = ["taskkill", "/f", "/pid", str(pid)] if WINDOWS else ["kill", "-KILL", str(pid)]
    subprocess.run(command, check=True, capture_output=True)


def check():
    source = pathlib.Path(__file__).with_name("fake_rpc_server.rs")
    subprocess.run(["rustc", "--edition", "2024", "-o", RPC_SERVER, source], check=True)

    probe = [WORKER, "probe", "--worker-id", "probe", "--host", "127.0.0.1:9"]
    handshake = subprocess.run(probe, check=True, capture_output=True, text=True).stdout
    print(handshake)
    assert json.loads(handshake)["memory_tiers"], "no memory was found"

    address = "127.0.0.1:19000"
    model = ["--layers", "4", "--layer-mib", "1"]
    host = Program("host", HOST, "serve", *model, "--listen", address, "--no-advertise")
    host.wait_for("listening")
    ports = ["--control-port", "19010", "--tensor-port", "19011"]
    join = ["join", "--worker-id", "W", "--host", address, "--rpc-server", RPC_SERVER]
    worker = Program("worker", WORKER, *join, *ports)
    host.wait_for("llama.cpp options")
    worker.wait_for("layers 1-4 in MEMORY_CATEGORY_CAT1_GPU")
    print("SMOKE joined")

    [server] = rpc_servers()
    kill(server)
    host.wait_for("W left")
    host.wait_for("W joined", times=2)
    worker.wait_for("layers 1-4", times=2)
    print("SMOKE recovered after the rpc-server was killed")

    worker.interrupt()
    host.wait_for("W left", times=2)
    host.interrupt()
    time.sleep(0.5)
    assert rpc_servers() == [], "an rpc-server was left running"
    print("SMOKE stopped cleanly")


try:
    check()
except BaseException:
    for program in running:
        print(f"--- {program.name}\n{program.output()}")
    raise
finally:
    for program in running:
        if program.process.poll() is None:
            program.process.kill()
    for pid in rpc_servers():
        kill(pid)
