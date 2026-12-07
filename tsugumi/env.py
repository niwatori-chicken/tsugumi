"""Settings from environment variables: TSUGUMI_<NAME>, with the old names TSUMI_<NAME> and QE_<NAME> still accepted,
and the bare <NAME> last (the debug / experiment switches were read without a prefix before; doc/14 uses those names)."""
import os


def env(name, default=None):
    for prefix in ("TSUGUMI_", "TSUMI_", "QE_", ""):
        v = os.environ.get(prefix + name)
        if v is not None:
            return v
    return default
