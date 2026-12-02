"""Run reviewed executable changes with read-only inputs and no host credentials."""

import ast
from contextlib import closing, contextmanager
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tarfile
import tempfile


MODEL_FILES = (
    "kernel_state.pt",
    "symbol_relations.pt",
    "sequence.pt",
    "sequence_templates.json",
    "commands.pt",
    "public_commands.pt",
    "diffusion.pt",
    "public_ranking.json",
    "vocabulary.json",
    "public_vocabulary.json",
)


def clean_env():
    keys = {
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "PATH",
        "TEMP",
        "TMP",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "LD_LIBRARY_PATH",
        "CONDA_PREFIX",
        "CUDA_PATH",
        "CUDA_VISIBLE_DEVICES",
        "NUMBER_OF_PROCESSORS",
        "CAD_MODEL_DIR",
        "CAD_STATE_DIR",
        "CAD_CASE_TIMEOUT",
        "DISPLAY",
        "XAUTHORITY",
    }
    scratch = Path(tempfile.gettempdir()) / "cad-regression-home"
    scratch.mkdir(exist_ok=True)
    return {
        **{k: v for k, v in os.environ.items() if k.upper() in keys},
        "CAD_BACKGROUND": "0",
        "PYTHONNOUSERSITE": "1",
        **{k: str(scratch) for k in ("USERPROFILE", "HOME", "APPDATA", "LOCALAPPDATA")},
    }


@contextmanager
def running_worker(command, **kwargs):
    if os.name != "nt":
        process = subprocess.Popen(command, start_new_session=True, **kwargs)
        try:
            yield process
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=15)
        return

    import sys
    import win32api
    import win32con
    import win32job

    bootstrap = (
        "import subprocess, sys\n"
        "if sys.stdin.buffer.read(1) != b'G': sys.exit(125)\n"
        "sys.exit(subprocess.run(sys.argv[1:], stdin=subprocess.DEVNULL).returncode)"
    )
    job = win32job.CreateJobObject(None, "")
    process = None
    try:
        limits = win32job.QueryInformationJobObject(
            job, win32job.JobObjectExtendedLimitInformation
        )
        limits["BasicLimitInformation"]["LimitFlags"] |= (
            win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        win32job.SetInformationJobObject(
            job, win32job.JobObjectExtendedLimitInformation, limits
        )
        process = subprocess.Popen(
            [sys.executable, "-I", "-S", "-c", bootstrap, *command],
            stdin=subprocess.PIPE,
            **kwargs,
        )
        access = win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE
        with closing(win32api.OpenProcess(access, False, process.pid)) as handle:
            win32job.AssignProcessToJobObject(job, handle)
        process.stdin.write(b"G")
        process.stdin.close()
        yield process
    finally:
        job.Close()
        if process is not None:
            if not process.stdin.closed:
                process.stdin.close()
            process.wait(timeout=15)


def verified_factory_change(tree, base, head):
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(tree), *args], text=True, encoding="utf8"
        )

    if git("diff", "--name-only", base, head).splitlines() != ["cad_sequence.py"]:
        return False

    def split(version):
        module = ast.parse(git("show", version + ":cad_sequence.py"))
        declaration = next(
            n
            for n in module.body
            if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "FACTORIES"
        )
        table = ast.literal_eval(declaration.value)
        declaration.value = ast.Constant(None)
        return ast.dump(module), {(k, m) for k, v in table.items() for m in v.split()}

    try:
        old, a = split(base)
        new, b = split(head)
    except (ValueError, StopIteration, TypeError, AttributeError):
        return False
    safe = {
        ("Vertex", "makeVertex"),
        ("Edge", "makeLine"),
        ("Solid", "makeCone"),
        ("Solid", "makeTorus"),
    }
    return old == new and a < b and b - a <= safe


def container_gate(root, base, head, case, corpus, output, *, models):
    docker = shutil.which("docker")
    if not docker:
        return None
    tag = "generative-cad-regression:local"
    with tempfile.TemporaryDirectory() as context:
        shutil.copyfile(root / "quality" / "Dockerfile", Path(context) / "Dockerfile")
        shutil.copyfile(root / "requirements.txt", Path(context) / "requirements.txt")
        subprocess.run([docker, "build", "--tag", tag, context], check=True)
    image = subprocess.check_output(
        [docker, "image", "inspect", "--format", "{{.Id}}", tag], text=True
    ).strip()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp)
        for kind, rev in (("base", base), ("head", head)):
            blob = subprocess.check_output(
                ["git", "-C", str(root), "archive", "--format=tar", rev]
            )
            with tarfile.open(fileobj=io.BytesIO(blob)) as archive:
                archive.extractall(folder / kind, filter="data")
        trusted = folder / "harness"
        trusted.mkdir()
        for name in (
            "quality_gate.py",
            "legacy_gate.py",
            "quality_oracle.py",
            "replay_witness.py",
            "isolated_gate.py",
        ):
            shutil.copyfile(root / name, trusted / name)
        (trusted / "quality").mkdir()
        shutil.copyfile(root / "quality/holdout.json", trusted / "quality/holdout.json")
        model_inputs = folder / "models"
        model_inputs.mkdir()
        for name in MODEL_FILES:
            if (models / name).is_file():
                shutil.copyfile(models / name, model_inputs / name)
        mounts = [
            (folder / "base", "/base"),
            (folder / "head", "/head"),
            (trusted, "/harness"),
            (model_inputs, "/models"),
            (case, "/input/case.json"),
            (corpus, "/input/cases.jsonl"),
        ]
        args = [
            docker,
            "run",
            "--rm",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--tmpfs",
            "/tmp:rw,exec",
            "-e",
            "CAD_BACKGROUND=0",
            "-e",
            "CAD_MODEL_DIR=/models",
            "-e",
            "CAD_STATE_DIR=/tmp/cad",
        ]
        for local, remote in mounts:
            args += [
                "--mount",
                f"type=bind,source={local.resolve()},target={remote},readonly",
            ]
        results = output / "isolated"
        results.mkdir(exist_ok=True)
        args += [
            "--mount",
            f"type=bind,source={results.resolve()},target=/results",
            image,
        ]

        def run(*cmd):
            subprocess.run([*args, *cmd], check=True, timeout=4 * 3600)

        for kind in ("base", "head"):
            run(
                "python",
                "/harness/replay_witness.py",
                "/" + kind,
                "/input/case.json",
                "/results/" + kind + ".json",
            )
        run("xvfb-run", "-a", "python", "-m", "unittest", "discover", "-s", "/head")
        run(
            "python",
            "/harness/legacy_gate.py",
            "compare",
            "--base",
            "/base",
            "--target",
            "/head",
            "--models",
            "/models",
            "--out",
            "/results/legacy",
        )
        run(
            "python",
            "/harness/quality_gate.py",
            "compare",
            "--base",
            "/base",
            "--target",
            "/head",
            "--corpus",
            "/input/cases.jsonl",
            "--out",
            "/results",
        )
        return [
            json.loads((results / (k + ".json")).read_text(encoding="utf8"))
            for k in ("base", "head")
        ]
