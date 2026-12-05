"""Dynamic class loading from dotted import paths."""
import importlib


def load_class(dotted_path: str) -> type:
    if not dotted_path or "." not in dotted_path:
        raise ValueError(f"Invalid class path: {dotted_path!r} (must contain a dot)")
    module_path, _, class_name = dotted_path.rpartition(".")
    try:
        module = importlib.import_module(module_path)
    except ImportError as e:
        raise ImportError(
            f"Could not import module '{module_path}' for class '{dotted_path}': {e}"
        ) from e
    if not hasattr(module, class_name):
        raise ImportError(f"Class '{class_name}' not found in module '{module_path}'")
    return getattr(module, class_name)
