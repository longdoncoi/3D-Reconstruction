"""Tool registry for organizing and retrieving tool definitions."""
from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

from .action_manifest import action_catalog, action_ids
from .definition import ToolDefinition
from .schema import build_tool_models, grammar_schema

logger = logging.getLogger("ai_assistant.tools.registry")


class ToolRegistry:
    """Registry for agent tools."""
    
    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._models: dict[str, type] | None = None
        self._grammar: str | None = None

    def register(self, tool: ToolDefinition) -> None:
        """Register a single tool."""
        self._tools[tool.name] = tool
        self._models = None
        self._grammar = None

    def get(self, tool_name: str) -> ToolDefinition | None:
        """Retrieve a tool by name."""
        return self._tools.get(tool_name)

    def get_all(self) -> list[ToolDefinition]:
        """Get all registered tools."""
        return list(self._tools.values())

    def names(self) -> list[str]:
        """Return all registered tool names."""
        return list(self._tools.keys())

    def _resolved_tools(self) -> list[ToolDefinition]:
        """Render live action choices without mutating the stored definitions."""
        tools = self.get_all()
        for index, spec in enumerate(tools):
            if spec.name == "application_action" and "action" in spec.parameters:
                params = dict(spec.parameters)
                params["action"] = {**params["action"], "enum": sorted(action_ids())}
                tools[index] = replace(
                    spec, description=f"{spec.description}\n{action_catalog()}", parameters=params,
                )
        return tools

    @property
    def models(self) -> dict[str, type]:
        """Get the compiled Pydantic models for all tools."""
        if self._models is None:
            self._models = build_tool_models(self._resolved_tools())
        return self._models

    @property
    def grammar(self) -> str:
        """Get the llama.cpp grammar JSON schema for all tools."""
        if self._grammar is None:
            self._grammar = grammar_schema(self.get_all())
        return self._grammar
        
    def get_openai_tools(self) -> list[dict[str, Any]]:
        """Get the tools in OpenAI's API format."""
        return [spec.to_openai_format() for spec in self._resolved_tools()]
