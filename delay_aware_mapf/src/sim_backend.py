# src/sim_backend.py
"""
Explicit simulator backend selector (T11).

Supports strict backend selection (`backend="cpp"`, `"python"`, or `"auto"`).
Scientific publication runs must specify an explicit backend or set
`allow_fallback=False` so a missing compiled extension never silently substitutes
the Python backend.
"""
from __future__ import annotations

import warnings


def get_sim_module(
    prefer_cpp: bool = True,
    require_cpp: bool = False,
    backend: str | None = None,
):
    """
    Loads the requested simulator backend.
      - backend="cpp" or require_cpp=True: imports `vec_mapf_sim` and raises ImportError if absent.
      - backend="python" or prefer_cpp=False: imports `py_mapf_sim` directly.
      - backend="auto" (default when backend=None and prefer_cpp=True): tries C++ then warns & falls back.
    """
    mode = backend
    if mode is None:
        if require_cpp:
            mode = "cpp"
        elif not prefer_cpp:
            mode = "python"
        else:
            mode = "auto"

    if mode not in {"cpp", "python", "auto"}:
        raise ValueError(f"Unsupported simulator backend: {mode!r}")

    if mode == "cpp":
        import vec_mapf_sim as sim_mod  # type: ignore[import-not-found]
        return sim_mod, "cpp"

    if mode == "auto":
        try:
            import vec_mapf_sim as sim_mod  # type: ignore[import-not-found]
            return sim_mod, "cpp"
        except ImportError:
            warnings.warn(
                "Compiled C++ module `vec_mapf_sim` not found; using pure-Python "
                "`py_mapf_sim` fallback. Set require_cpp=True / backend='cpp' to fail fast.",
                RuntimeWarning,
                stacklevel=2,
            )

    import py_mapf_sim as sim_mod
    return sim_mod, "python"
