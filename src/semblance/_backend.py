def _select() -> str:
    import os

    requested = os.environ.get("SEMBLANCE_BACKEND", "auto")
    if requested == "python":
        return requested
    if requested not in ("auto", "native"):
        raise ValueError("Set SEMBLANCE_BACKEND to auto, python or native")
    try:
        import _semblance_native as extension
    except ModuleNotFoundError as error:
        if error.name != "_semblance_native":
            raise
        if requested == "native":
            raise ImportError(
                "Native Semblance is unavailable. Install the matching native wheel or select SEMBLANCE_BACKEND=python"
            ) from error
        return "python"
    from pathlib import Path

    # A checkout can shadow an older installed wheel
    root = Path(__file__).resolve().parents[1]
    project = root.parent / "pyproject.toml"
    if root.name == "src" and project.is_file():
        import tomllib

        with project.open("rb") as stream:
            expected = tomllib.load(stream)["project"]["version"]
    else:
        from importlib.metadata import version

        expected = version("tome-ml-semblance")
    if (
        getattr(extension, "version", None) != expected
        or not callable(getattr(extension, "Agent", None))
        or not callable(getattr(extension, "bind_character", None))
        or not callable(getattr(extension, "evaluate_actions", None))
        or not hasattr(getattr(extension, "Outcomes", None), "pending_feedback")
    ):
        raise ImportError(
            f"Incompatible Semblance extension. Install version {expected} or select SEMBLANCE_BACKEND=python"
        )
    return "native"


# Resolve the owner at load time so native pickles also work without the extension
def _restore_owner(data):
    if isinstance(data, bytes):
        if data.startswith(b"AG"):
            from . import Agent

            return Agent.restore(data)
        from . import Character

        return Character.restore(data)
    from . import OutcomeLearner

    return OutcomeLearner.restore(data)


def _restore_action(state):
    from . import Action

    action = object.__new__(Action)
    action.__setstate__(state)
    return action


def _copy_docs(adapter, reference):
    if not adapter.__doc__:
        adapter.__doc__ = reference.__doc__
    for name, method in vars(adapter).items():
        if isinstance(method, classmethod):
            method = method.__func__
        if not name.startswith("_") and callable(method):
            method.__doc__ = getattr(reference, name).__doc__


class _Owner:
    def __reduce__(self):
        from . import _restore_owner

        return _restore_owner, (self.save(),)

    def __copy__(self):
        return type(self).restore(self.save())

    def __deepcopy__(self, memo):
        return self.__copy__()
