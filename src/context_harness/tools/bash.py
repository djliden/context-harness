from __future__ import annotations

import asyncio

from context_harness.tools.base import ToolResult


class BashTool:
    """Executes bash commands. Captures stdout/stderr."""

    name = "bash"
    description = "Execute a bash command and return the output"
    parameters: dict = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The bash command to execute",
            }
        },
        "required": ["command"],
    }

    def __init__(self, timeout: float = 30.0) -> None:
        self.timeout = timeout

    async def execute(self, command: str = "", **kwargs: object) -> ToolResult:  # **kwargs intentional: absorbs unexpected args for Tool protocol compatibility
        if not command:
            return ToolResult(
                tool_name=self.name,
                output="",
                success=False,
                error="No command provided",
            )

        try:
            process = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(),
                    timeout=self.timeout,
                )
            except asyncio.TimeoutError:
                process.kill()
                await process.communicate()
                return ToolResult(
                    tool_name=self.name,
                    output="",
                    success=False,
                    error=f"Command timed out after {self.timeout}s",
                )

            stdout_text = stdout.decode("utf-8", errors="replace")
            stderr_text = stderr.decode("utf-8", errors="replace")

            if stderr_text and process.returncode == 0:
                output = stdout_text.strip()
                if stderr_text.strip():
                    output += f"\n[stderr]: {stderr_text.strip()}"
            elif stderr_text:
                output = stdout_text + ("\n" if stdout_text else "") + stderr_text
            else:
                output = stdout_text

            return ToolResult(
                tool_name=self.name,
                output=output.strip(),
                success=process.returncode == 0,
                error=stderr_text.strip() if process.returncode != 0 else None,
            )

        except Exception as e:
            return ToolResult(
                tool_name=self.name,
                output="",
                success=False,
                error=str(e),
            )
