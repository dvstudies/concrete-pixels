"""Template resolution: turns `{col}` and `{col.key}` placeholders into per-row strings.

The framework calls resolve_template() once per step, before invoking run_batch.
"""
import json
import re

import pandas as pd

_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_]\w*)(?:\.([a-zA-Z_]\w*))?\}")


def resolve_template(template: str, df: pd.DataFrame, input_columns: list) -> list:
    """Resolve template across df[input_columns] row by row.

    Returns list[str] with one entry per row. Plain {col} substitutes the cell
    as-is; {col.key} parses the cell as JSON and extracts the named field.
    Any malformed JSON or missing key raises ValueError naming the row + column.
    """
    placeholders = [
        (m.group(0), m.group(1), m.group(2))
        for m in _PLACEHOLDER_RE.finditer(template)
    ]
    out = []
    sub_df = df[input_columns]
    for idx, row in sub_df.iterrows():
        s = template
        for full, col, key in placeholders:
            cell = row[col]
            if key is None:
                value = "" if cell is None else str(cell)
            else:
                try:
                    parsed = json.loads(cell)
                except (json.JSONDecodeError, TypeError) as e:
                    raise ValueError(
                        f"Template '{template}': row {idx}, column '{col}' is not valid JSON "
                        f"(needed to extract '.{key}'): {e}"
                    ) from e
                if not isinstance(parsed, dict) or key not in parsed:
                    raise ValueError(
                        f"Template '{template}': row {idx}, column '{col}' JSON has no key '{key}'"
                    )
                value = "" if parsed[key] is None else str(parsed[key])
            s = s.replace(full, value, 1)
        out.append(s)
    return out
