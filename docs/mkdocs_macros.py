import pathlib as pl
from collections.abc import Mapping

import pandas as pd


def define_env(env):
    @env.macro
    def oaklib_compliance() -> str:
        """The tables of implemented, unsupported and unimplemented oaklib interfaces."""
        from omop_graph.oaklib_interface._compliance import claimed_interfaces, unsupported_methods
        from omop_graph.oaklib_interface.unsupported import NOT_CLAIMED

        lines = [
            "#### Implemented interfaces",
            "",
            "| Interface | Methods | Not supported |",
            "| --- | --- | --- |",
            *(
                f"| `{row.name}` | {row.methods} | {row.unsupported} |"
                for row in claimed_interfaces()
            ),
            "",
            "#### Methods that are not supported",
            "",
            "| Method | Reason |",
            "| --- | --- |",
            *(
                f"| `{method.label}` | {method.reason} |"
                for method in unsupported_methods()
                if method.interface not in NOT_CLAIMED
            ),
            "",
            "#### Interfaces that are not implemented",
            "",
            "| Interface | Reason |",
            "| --- | --- |",
            *(f"| `{name}` | {reason} |" for name, reason in sorted(NOT_CLAIMED.items())),
        ]
        return "\n".join(lines)

    @env.macro
    def graph_capabilities() -> str:
        """One row for each capability mixin of the knowledge graph, bases first."""
        import inspect

        from omop_graph.graph.capabilities._core import GraphCore
        from omop_graph.graph.kg import KnowledgeGraph

        def members(capability: type) -> list[str]:
            names = [
                name
                for name, value in vars(capability).items()
                if not name.startswith("_")
                and (
                    inspect.isroutine(value)
                    or isinstance(value, property | classmethod | staticmethod)
                )
            ]
            names += [
                name for name in inspect.get_annotations(capability) if not name.startswith("_")
            ]
            return list(dict.fromkeys(names))

        lines = [
            "| Capability | Purpose | Builds on | Members |",
            "| --- | --- | --- | --- |",
        ]
        for capability in reversed(KnowledgeGraph.__mro__):
            if not issubclass(capability, GraphCore) or capability is KnowledgeGraph:
                continue
            purpose = (inspect.getdoc(capability) or "").splitlines()[0].rstrip(".")
            bases = ", ".join(
                f"`{base.__name__}`" for base in capability.__bases__ if issubclass(base, GraphCore)
            )
            names = ", ".join(f"`{name}`" for name in members(capability))
            lines.append(f"| `{capability.__name__}` | {purpose} | {bases or '-'} | {names} |")
        return "\n".join(lines)

    @env.macro
    def to_grouped_table(
        file_path: str,
        group_cols: list[int] | None = None,
        displayed_cols: list[int] | None = None,
        sort_cols: list[int] | None = None,
        col_mappings: Mapping[str, str] | None = None,
    ):
        if group_cols is None:
            group_cols = [0]

        absolute_path = (pl.Path(env.project_dir) / file_path).resolve()

        if not absolute_path.exists():
            return f"**Error:** Could not find file at `{absolute_path}`"

        suffix_loader_map = {".csv": pd.read_csv, ".xlsx": pd.read_excel}
        loader_fn = suffix_loader_map[absolute_path.suffix]

        df = loader_fn(absolute_path, usecols=displayed_cols)

        if sort_cols is not None:
            sort_names = [df.columns[i] for i in sort_cols]
            df = df.sort_values(by=sort_names).reset_index(drop=True)

        if col_mappings is not None:
            df = df.rename(columns=col_mappings)

        df = df.dropna(subset=df.columns[group_cols])

        span_counts_map = {}
        for i, col_idx in enumerate(group_cols):
            relevant_cols = group_cols[: i + 1]
            group_changes = (df.iloc[:, relevant_cols] != df.iloc[:, relevant_cols].shift()).any(
                axis=1
            )
            span_counts_map[col_idx] = group_changes.cumsum().value_counts(sort=False).tolist()

        table_style = "width: 100%; border-collapse: collapse; margin-bottom: 1rem;"
        cell_style = "border: 1px solid var(--md-typeset-table-color, #e0e0e0); padding: 12px; text-align: left;"
        header_style = (
            cell_style
            + " background-color: var(--md-default-bg-color, #f5f5f5); font-weight: bold;"
        )

        html = f'<table style="{table_style}">'
        html += "<thead><tr>"

        for col in df.columns:
            html += f'<th style="{header_style}">{col}</th>'
        html += "</tr></thead>"

        html += "<tbody>"

        span_idx_map = {c: 0 for c in group_cols}
        rows_to_skip_map = {c: 0 for c in group_cols}

        for i, row in df.iterrows():
            highest_change_level = -1
            for level, col_idx in enumerate(group_cols):
                if rows_to_skip_map[col_idx] == 0:
                    highest_change_level = level
                    break

            if highest_change_level == 0 and i > 0:
                html += '<tr style="border-top: 2px solid var(--md-default-fg-color, #666);">'
            elif highest_change_level > 0 and i > 0:
                html += '<tr style="border-top: 2px solid var(--md-typeset-table-color, #b0b0b0);">'
            else:
                html += "<tr>"

            for j, val in enumerate(row):
                display_val = "" if pd.isna(val) else val
                if j in group_cols:
                    if rows_to_skip_map[j] == 0:
                        span = span_counts_map[j][span_idx_map[j]]
                        group_style = (
                            cell_style
                            + " vertical-align: middle; font-weight: bold; background-color: var(--md-code-bg-color, #fafafa);"
                        )
                        html += f'<td rowspan="{span}" style="{group_style}">{display_val}</td>'
                        rows_to_skip_map[j] = span - 1
                        span_idx_map[j] += 1
                    else:
                        rows_to_skip_map[j] -= 1
                        continue
                else:
                    html += f'<td style="{cell_style}">{display_val}</td>'
            html += "</tr>"

        html += "</tbody></table>"
        return html
