from dynaconf import Dynaconf
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

settings = Dynaconf(
    root_path = BASE_DIR,
    envvar_prefix="DYNACONF",
    settings_files=['settings.toml', '.secrets.toml'],
)
# `envvar_prefix` = export envvars with `export DYNACONF_FOO=bar`.
# `settings_files` = Load these files in the order.
