"""Compiling and caching the bundled Stan models.

Bundled ``.stan`` source files live inside the installed package, which may
be a read-only location (e.g. system site-packages) -- CmdStan needs to
write a compiled binary next to the ``.stan`` file, so we copy the source
into a writable, per-user cache directory before compiling there. The cached
copy is keyed by a hash of the source, so a new pyrater release that changes
a bundled model automatically invalidates any stale compiled binary instead
of silently reusing one compiled from different source.
"""

from __future__ import annotations

import hashlib
import re
from functools import cache
from importlib import resources
from pathlib import Path

import platformdirs
from cmdstanpy import CmdStanModel


def _cache_dir() -> Path:
    return Path(platformdirs.user_cache_dir("pyrater")) / "stan"


def _cached_path(content: bytes, filename: str, cache_dir: Path) -> Path:
    digest = hashlib.sha256(content).hexdigest()[:16]
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem, suffix = Path(filename).stem, Path(filename).suffix
    dest = cache_dir / f"{stem}-{digest}{suffix}"
    if not dest.exists():
        dest.write_bytes(content)
    return dest


def _cached_stan_path(stan_file: str) -> Path:
    content = resources.files("pyrater.stan").joinpath(stan_file).read_bytes()
    return _cached_path(content, stan_file, _cache_dir())


OUTPUT_BLOCKS = ("parameters", "transformed parameters", "generated quantities")

_BLOCK_HEADER = re.compile(
    r"\b(functions|transformed data|data|transformed parameters|parameters|model"
    r"|generated quantities)\s*$"
)
_DECLARATION = re.compile(
    r"""^(?:array\s*\[(?P<array>[^\]]*)\]\s*)?
        (?P<type>int|real|complex|vector|row_vector|matrix|simplex|unit_vector|
                 sum_to_zero_vector|ordered|positive_ordered|cov_matrix|corr_matrix|
                 cholesky_factor_cov|cholesky_factor_corr)\b
        \s*(?:<[^>]*>)?\s*
        (?:\[(?P<shape>[^\]]*)\])?
        \s*(?P<name>[A-Za-z_]\w*)\s*(?:=|$)""",
    re.VERBOSE,
)


def _split_dims(text: str | None) -> list[str]:
    return [d.strip() for d in text.split(",")] if text else []


def declared_outputs(stan_file: str) -> dict[str, dict[str, list[str]]]:
    """The variables a bundled model writes to its output, by block.

    Returns ``{block: {name: dims}}`` for the three blocks whose top-level
    declarations CmdStan reports (``parameters``, ``transformed parameters``,
    ``generated quantities``). ``dims`` are the declared sizes as Stan source
    text, outermost first, the way ArviZ lays the variable out after
    ``(chain, draw)``: ``array[J, K] simplex[K] beta`` gives ``["J", "K", "K"]``.
    Locals inside nested ``{ ... }`` scopes are not outputs and are left out.
    """
    source = resources.files("pyrater.stan").joinpath(stan_file).read_text()
    source = re.sub(r"/\*.*?\*/", " ", source, flags=re.DOTALL)
    source = "\n".join(line.split("//")[0] for line in source.splitlines())

    outputs: dict[str, dict[str, list[str]]] = {block: {} for block in OUTPUT_BLOCKS}
    depth, block, statement = 0, None, ""
    for char in source:
        if char == "{":
            if depth == 0:
                header = _BLOCK_HEADER.search(statement.strip())
                block = header.group(1) if header else None
            depth += 1
            statement = ""
        elif char == "}":
            depth -= 1
            statement = ""
        elif char == ";":
            if depth == 1 and block in outputs:
                match = _DECLARATION.match(" ".join(statement.split()))
                if match:
                    dims = _split_dims(match["array"]) + _split_dims(match["shape"])
                    outputs[block][match["name"]] = dims
            statement = ""
        else:
            statement += char
    return outputs


@cache
def get_compiled_model(stan_file: str) -> CmdStanModel:
    """Compile (or fetch an already-compiled) bundled Stan model.

    Compilation happens in a writable per-user cache dir, keyed by content
    hash (see module docstring), and is memoized in-process so repeated
    `.fit()` calls within the same run don't repeatedly hit the filesystem.
    """
    stan_path = _cached_stan_path(stan_file)
    return CmdStanModel(stan_file=str(stan_path))
