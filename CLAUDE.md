# oci-turboinference

Terraform stack (OCI Resource Manager) plus `profiler/`, a Python package that picks the inference backend and quantization for the detected hardware.
Tests: `uv run pytest`.
Never run `terraform apply` or `scripts/setup.sh` from a dev checkout: they create billed OCI resources and rewrite /etc and /opt as root.
Installers run as root against absolute paths: keep new paths overridable by env var (like `KEY_FILE`/`CONF_FILE` in `scripts/install-nginx-auth.sh`) so `tests/test_install_scripts.py` can run them against stub binaries.
