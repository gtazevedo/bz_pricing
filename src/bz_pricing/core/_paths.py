import os
from typing import Optional, Union


def resolve_data_dir(subdir: str, data_dir: Optional[str] = None) -> str:
    """
    Resolve o diretório de dados/cache sem depender de criação automática no diretório corrente.
    Prioridade: `data_dir` explícito -> `BZ_PRICING_DATA_DIR` -> `./dados/<subdir>` existente -> cache do usuário.
    """
    if data_dir is not None:
        return str(data_dir)
    env_dir = os.environ.get("BZ_PRICING_DATA_DIR", "").strip()
    if env_dir:
        return os.path.join(env_dir, subdir)
    local_candidate = os.path.join("dados", subdir)
    if os.path.isdir(local_candidate):
        return local_candidate
    if os.name == "nt":
        cache_root = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.cache")
    else:
        cache_root = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(cache_root, "bz_pricing", subdir)


def resolve_ssl_verify(verify_ssl: Union[bool, str, None] = None) -> Union[bool, str]:
    """Resolve política de verificação TLS (True por padrão, ou caminho em `BZ_PRICING_CA_BUNDLE`)."""
    if verify_ssl is not None:
        return verify_ssl
    ca_bundle = os.environ.get("BZ_PRICING_CA_BUNDLE", "").strip()
    if ca_bundle:
        return ca_bundle
    return True
