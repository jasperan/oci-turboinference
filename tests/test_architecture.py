"""Contracts between the profiler, the shell installers and the Terraform stack.

The parts of this repo are glued together by names and paths that no compiler checks: the cloud-init template
variables, the files ``setup.sh`` writes and the systemd unit reads, the JSON keys ``start-inference.sh`` takes
from the profiler's ``InferenceConfig``, the dependencies ``setup.sh`` installs. Terraform and the root installers
cannot run in a dev checkout, so these tests read the files and check that the two sides still agree.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib.metadata
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from profiler.strategy import InferenceConfig

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
TERRAFORM = ROOT / "terraform"

# InferenceConfig fields that describe the choice to the operator; they never reach the server command line.
REPORT_ONLY_FIELDS = {"estimated_tps", "estimated_ttft_s", "tier", "throughput_class", "warning"}


def _read(path: Path) -> str:
    return path.read_text()


def _runtime_dependencies() -> set[str]:
    names = tomllib.loads(_read(ROOT / "pyproject.toml"))["project"]["dependencies"]
    return {re.split(r"[<>=!~;\[\s]", spec, maxsplit=1)[0].lower().replace("_", "-") for spec in names}


def _hcl_blocks(text: str, header: str) -> list[str]:
    """Bodies of the HCL blocks whose opening line matches ``header`` (balanced-brace scan)."""
    bodies = []
    for start in re.finditer(rf"^\s*{header}[^\n{{]*\{{", text, re.M):
        depth, i = 1, start.end()
        while depth and i < len(text):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        bodies.append(text[start.end() : i - 1])
    return bodies


def _tf_variable_default(name: str) -> str:
    (body,) = _hcl_blocks(_read(TERRAFORM / "variables.tf"), rf'variable\s+"{name}"')
    return re.search(r"^\s*default\s*=\s*(.+?)\s*$", body, re.M).group(1).strip('"')


# --- Python runtime ---------------------------------------------------------------------------------------


def test_profiler_imports_only_declared_dependencies() -> None:
    """setup.sh copies profiler/ to the instance and runs it with the system python3, so anything it imports
    beyond the standard library has to be a declared runtime dependency."""
    distributions = importlib.metadata.packages_distributions()
    needed: set[str] = set()
    for path in sorted((ROOT / "profiler").glob("*.py")):
        for node in ast.walk(ast.parse(_read(path))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                modules = [node.module or ""]
            else:
                continue
            for module in modules:
                top = module.split(".")[0]
                if top in sys.stdlib_module_names or top == "profiler":
                    continue
                needed |= {d.lower().replace("_", "-") for d in distributions.get(top, [top])}
    assert needed <= _runtime_dependencies(), (
        f"profiler/ imports {sorted(needed - _runtime_dependencies())}, which pyproject.toml does not declare"
    )


def test_setup_installs_the_declared_runtime_dependencies() -> None:
    """On an instance there is no uv: setup.sh pip-installs the runtime dependencies itself."""
    line = re.search(r"^\s*pip install ([^|&;>]+?)\s*(?:2>|\|\||$)", _read(SCRIPTS / "setup.sh"), re.M)
    assert line, "setup.sh no longer pip-installs the profiler's dependencies"
    installed = {t.lower().replace("_", "-") for t in line.group(1).split() if not t.startswith("-")}
    assert installed == _runtime_dependencies()


def test_benchmark_runs_as_a_module_from_the_repo_root() -> None:
    """The benchmark imports its sibling modules as ``profiler.*``, so it only works as ``-m profiler.benchmark``."""
    result = subprocess.run(
        [sys.executable, "-m", "profiler.benchmark", "--help"],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "--base-url" in result.stdout
    assert "-m profiler.benchmark" in _read(SCRIPTS / "benchmark.sh")


# --- profiler <-> launcher --------------------------------------------------------------------------------


def _launcher_config_keys() -> set[str]:
    """JSON keys start-inference.sh reads from the profiler's inference-config.json."""
    return set(re.findall(r'c\.get\(\\"(\w+)\\"', _read(SCRIPTS / "start-inference.sh")))


def test_setup_writes_the_whole_inference_config() -> None:
    """The launcher can only see what setup.sh serializes."""
    assert "asdict(config)" in _read(SCRIPTS / "setup.sh")


def test_launcher_reads_only_fields_the_profiler_writes() -> None:
    fields = {f.name for f in dataclasses.fields(InferenceConfig)}
    unknown = _launcher_config_keys() - fields
    assert not unknown, f"start-inference.sh reads {sorted(unknown)}, which InferenceConfig does not have"


def test_every_config_field_is_launched_or_reported() -> None:
    """A field the profiler computes but the launcher never reads has no effect on the running server."""
    fields = {f.name for f in dataclasses.fields(InferenceConfig)}
    assert REPORT_ONLY_FIELDS <= fields, f"stale REPORT_ONLY_FIELDS: {sorted(REPORT_ONLY_FIELDS - fields)}"
    ignored = fields - _launcher_config_keys() - REPORT_ONLY_FIELDS
    assert not ignored, (
        f"InferenceConfig fields {sorted(ignored)} are not read by scripts/start-inference.sh: "
        "wire them into the server command line or list them in REPORT_ONLY_FIELDS"
    )


# --- Terraform <-> cloud-init <-> setup.sh -------------------------------------------------------------------


def test_cloud_init_template_variables_are_all_supplied() -> None:
    template_vars = set(re.findall(r"\$\{(\w+)\}", _read(TERRAFORM / "cloud-init.yaml")))
    call = re.search(
        r'templatefile\("\$\{path\.module\}/cloud-init\.yaml",\s*\{(.*?)\}\)', _read(TERRAFORM / "main.tf"), re.S
    )
    assert call, "main.tf no longer renders cloud-init.yaml with templatefile()"
    supplied = set(re.findall(r"^\s*(\w+)\s*=", call.group(1), re.M))
    assert template_vars == supplied


def test_cloud_init_exports_what_setup_reads() -> None:
    setup = _read(SCRIPTS / "setup.sh")
    exported = set(re.findall(r"export (\w+)=", _read(TERRAFORM / "cloud-init.yaml")))
    assert exported, "cloud-init.yaml exports nothing to setup.sh"
    for name in sorted(exported):
        assert re.search(rf'^{name}="\${{{name}:-', setup, re.M), f"setup.sh never reads {name}"


@pytest.mark.parametrize(
    ("tf_variable", "env_name"),
    [("model_selection", "MODEL_ID"), ("api_port", "API_PORT"), ("install_pi_agent", "INSTALL_PI")],
)
def test_stack_and_manual_deploy_share_defaults(tf_variable: str, env_name: str) -> None:
    """The same deployment must come out of the Resource Manager stack and of ``sudo bash scripts/setup.sh``."""
    setup = re.search(rf'^{env_name}="\${{{env_name}:-([^}}]*)}}"', _read(SCRIPTS / "setup.sh"), re.M)
    assert setup, f"setup.sh has no default for {env_name}"
    assert _tf_variable_default(tf_variable) == setup.group(1)


def test_pi_agent_is_only_installed_when_install_pi_is_true() -> None:
    setup = _read(SCRIPTS / "setup.sh")
    gate = re.search(r'if \[ "\$INSTALL_PI" = "true" \]; then\n(.*?)\nelse', setup, re.S)
    assert gate, "setup.sh no longer gates the Pi agent on INSTALL_PI"
    assert "install-pi-agent.sh" in gate.group(1)
    assert setup.count("install-pi-agent.sh") == gate.group(1).count("install-pi-agent.sh")


def test_resource_manager_schema_only_describes_declared_variables() -> None:
    declared = set(re.findall(r'^variable\s+"(\w+)"', _read(TERRAFORM / "variables.tf"), re.M))
    schema = _read(TERRAFORM / "schema.yaml")
    listed = set(re.findall(r"^\s+- (\w+)\s*$", schema.split("\nvariables:\n")[0], re.M))
    described = set(re.findall(r"^  (\w+):\s*$", schema.split("\nvariables:\n")[1], re.M))
    assert listed | described <= declared, sorted((listed | described) - declared)


def test_raw_api_port_is_only_open_when_auth_is_off() -> None:
    """With auth enabled the nginx proxy on 8443 is the only entry point; leaving the raw port open bypasses the key."""
    rules = _hcl_blocks(_read(TERRAFORM / "main.tf"), r'dynamic\s+"ingress_security_rules"')
    for_each = {}
    for body in rules:
        port = re.search(r"\bmin\s*=\s*(\S+)", body).group(1)
        for_each[port] = re.sub(r"\s+", "", re.search(r"for_each\s*=\s*(.+)", body).group(1))
    assert for_each.get("var.api_port") == "var.enable_api_auth?[]:[1]"
    assert for_each.get("8443") == "var.enable_api_auth?[1]:[]"


# --- systemd unit <-> setup.sh <-> cloud-init -------------------------------------------------------------------


def test_service_unit_reads_the_files_setup_writes() -> None:
    unit = _read(SCRIPTS / "turboinference.service")
    setup = _read(SCRIPTS / "setup.sh")
    opt_dir = re.search(r'^OPT_DIR="([^"]+)"', setup, re.M).group(1)

    env_file = re.search(r"^EnvironmentFile=(\S+)", unit, re.M).group(1)
    assert env_file == f"{opt_dir}/inference-env"
    assert f'> "$OPT_DIR/{Path(env_file).name}"' in setup

    launcher, config = re.search(r"^ExecStart=(\S+) (\S+)\s*$", unit, re.M).groups()
    assert config == f"{opt_dir}/inference-config.json"
    assert re.search(r'^CONFIG_FILE="\$OPT_DIR/inference-config\.json"', setup, re.M)

    # cloud-init clones the repo to <opt_dir>/repo, which is where the unit expects the launcher
    assert launcher == f"{opt_dir}/repo/scripts/start-inference.sh"
    assert f"git clone https://github.com/jasperan/oci-turboinference.git {opt_dir}/repo" in _read(
        TERRAFORM / "cloud-init.yaml"
    )
    assert re.search(r"^WorkingDirectory=(\S+)", unit, re.M).group(1) == opt_dir

    # setup.sh installs the unit under the name the operator manages it by
    assert 'cp "$SCRIPT_DIR/turboinference.service" /etc/systemd/system/' in setup
    assert "systemctl enable turboinference" in setup


# --- shell ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("script", sorted(p.name for p in SCRIPTS.glob("*.sh")))
def test_shell_scripts_parse(script: str) -> None:
    """Most installers only ever run as root on a fresh instance, so a syntax error would surface there first."""
    result = subprocess.run(["bash", "-n", str(SCRIPTS / script)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
