"""Child process for scoring/code.py. Reads a job on stdin and prints one tagged JSON line."""

import contextlib
import io
import json
import os
import sys

MEMORY_BYTES = 512 * 1024 * 1024
CPU_SECONDS = 8
BLOCKED = ("socket.", "subprocess.", "ctypes.", "os.exec", "os.posix_spawn", "os.spawn",
           "shutil.", "winreg.")
BLOCKED_EXACT = {"os.system", "os.fork", "os.forkpty", "os.kill", "os.killpg", "os.remove",
                 "os.rename", "os.rmdir", "os.mkdir", "os.link", "os.symlink", "os.truncate",
                 "os.chmod", "os.chown", "os.listdir", "os.scandir", "signal.pthread_kill"}


def limit_resources():
    try:
        import resource
    except ImportError:  # Windows: the parent's timeout still applies.
        return
    for name, value in (("RLIMIT_CPU", CPU_SECONDS), ("RLIMIT_AS", MEMORY_BYTES),
                        ("RLIMIT_FSIZE", 1024 * 1024), ("RLIMIT_CORE", 0)):
        # macOS refuses some of these.
        with contextlib.suppress(ValueError, OSError, AttributeError):
            resource.setrlimit(getattr(resource, name), (value, value))


def install_guard():
    library = tuple({os.path.realpath(p) for p in sys.path if p})

    def guard(event, args):
        if event == "open":
            path, _, flags = args
            writing = isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)
            inside = isinstance(path, str) and os.path.realpath(path).startswith(library)
            if writing or not inside:
                raise PermissionError("file access is not allowed")
        elif event in ("os.listdir", "os.scandir"):
            # The import system lists library folders.
            path = args[0] if isinstance(args[0], str) else "."
            if not os.path.realpath(path).startswith(library):
                raise PermissionError(f"{event} is not allowed")
        elif event in BLOCKED_EXACT or event.startswith(BLOCKED):
            raise PermissionError(f"{event} is not allowed")

    sys.addaudithook(guard)


def main():
    job = json.load(sys.stdin)
    real_stdout = sys.stdout
    limit_resources()
    install_guard()
    report = {"outcomes": []}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        try:
            namespace = {"__name__": "candidate"}
            exec(compile(job["code"], "<candidate>", "exec"), namespace)  # noqa: S102
            function = namespace[job["entry_point"]]
        except KeyError:
            report["error"] = f"no function named {job['entry_point']}"
        except BaseException as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"[:300]
        else:
            for args in job["args"]:
                try:
                    # The JSON round trip turns tuples into lists and rejects odd types.
                    value = json.loads(json.dumps(function(*args)))
                    report["outcomes"].append({"value": value})
                except BaseException as exc:
                    message = f"{type(exc).__name__}: {exc}"[:300]
                    report["outcomes"].append({"error": message})
    real_stdout.write("\n" + job["token"] + json.dumps(report) + "\n")
    real_stdout.flush()


if __name__ == "__main__":
    main()
