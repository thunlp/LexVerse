# Copyright 2025-2026 Alex Shaw and the Harbor Framework Team
# Portions of this file are derived from Harbor (https://github.com/laude-institute/harbor, v0.20.0).
# Modified by the LexVerse Contributors for LexVerse package integration and legal capability support.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import shlex
from typing import override

from lexverse.agents.model_connection import ModelConnectionSpec
from lexverse.agents.external.base import (
    BaseInstalledAgent,
    CliFlag,
    with_prompt_template,
)
from lexverse.environments.base import ExecutionEnvironment
from lexverse.models.agent.context import AgentContext
from lexverse.models.agent.name import AgentName
from lexverse.models.trajectories import Agent, Step, Trajectory
from lexverse.utils.trajectory_utils import format_trajectory_json


class Aider(BaseInstalledAgent):
    """
    The Aider agent installs https://aider.chat/ into the task container and attempts to
    solve the task using Aider's scripting mode.
    """
    MODEL_CONNECTION = ModelConnectionSpec()

    SUPPORTS_SKILLS = True
    MCP_TRANSPORTS = frozenset({"stdio", "sse", "streamable-http"})
    SUPPORTS_MCP_ENV = True
    SUPPORTS_ATIF: bool = True
    SUPPORTS_RESUME: bool = True

    CLI_FLAGS = [
        CliFlag(
            "reasoning_effort",
            cli="--reasoning-effort",
            type="str",
        ),
        CliFlag(
            "thinking_tokens",
            cli="--thinking-tokens",
            type="int",
        ),
        CliFlag(
            "cache_prompts",
            cli="--cache-prompts",
            type="bool",
        ),
        CliFlag(
            "auto_lint",
            cli="--auto-lint",
            type="bool",
        ),
        CliFlag(
            "auto_test",
            cli="--auto-test",
            type="bool",
        ),
        CliFlag(
            "test_cmd",
            cli="--test-cmd",
            type="str",
        ),
        CliFlag(
            "stream",
            cli="--stream",
            type="bool",
        ),
        CliFlag(
            "map_tokens",
            cli="--map-tokens",
            type="int",
        ),
    ]

    @staticmethod
    @override
    def name() -> str:
        return AgentName.AIDER.value

    @override
    def get_version_command(self) -> str | None:
        return 'if [ -f "$HOME/.local/bin/env" ]; then . "$HOME/.local/bin/env"; fi; aider --version'

    @override
    def parse_version(self, stdout: str) -> str:
        text = stdout.strip()
        for line in text.splitlines():
            line = line.strip()
            if line:
                return line.removeprefix("aider").strip()
        return text

    @override
    async def install(self, environment: ExecutionEnvironment) -> None:
        await self.exec_as_root(
            environment,
            command="apt-get update && apt-get install -y curl",
            env={"DEBIAN_FRONTEND": "noninteractive"},
        )
        await self.exec_as_agent(
            environment,
            command=(
                "set -euo pipefail; "
                "curl -LsSf https://aider.chat/install.sh | sh && "
                'if [ -f "$HOME/.local/bin/env" ]; then source "$HOME/.local/bin/env"; fi && '
                "aider --version"
            ),
        )

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        from pathlib import Path
        import re
        root = Path(self.logs_dir)
        path = root / "aider.chat.history.md"
        if not path.is_file():
            return
        text = path.read_text(encoding="utf-8", errors="replace")
        turns = list(re.finditer(r"(?m)^####[^\n]*(?:\n####[^\n]*)*\n", text))
        if not turns:
            return
        steps: list[Step] = []
        step_id = 0
        for idx, m in enumerate(turns):
            user_prompt = "\n".join(
                line.removeprefix("####").strip()
                for line in m.group(0).splitlines()
                if line.startswith("####")
            ).strip()
            if user_prompt:
                step_id += 1
                steps.append(Step(step_id=step_id, source="user", message=user_prompt))
            end_pos = turns[idx + 1].start() if idx + 1 < len(turns) else len(text)
            body = text[m.end() : end_pos]
            reply = re.split(r"(?m)^> Tokens:|^# aider chat started", body)[0].strip()
            if reply:
                step_id += 1
                steps.append(
                    Step(
                        step_id=step_id,
                        source="agent",
                        model_name=self.model_name,
                        message=reply,
                    )
                )
        if steps:
            traj = Trajectory(
                schema_version="ATIF-v1.6",
                session_id="aider-session",
                agent=Agent(
                    name=self.name(),
                    version=self._version or "unknown",
                    model_name=self.model_name,
                ),
                steps=steps,
            )
            (root / "trajectory.json").write_text(
                format_trajectory_json(traj.to_json_dict()), encoding="utf-8"
            )

    @override
    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: ExecutionEnvironment,
        context: AgentContext,
    ) -> None:
        instruction_text = instruction
        if self.skills_dir:
            instruction_text += f"\n\nSkills:\nDomain and tool skills are mounted read-only at {self.skills_dir} (each subdirectory contains a SKILL.md).\n"
        if self.mcp_servers:
            instruction_text += "\nMCP Servers:\n"
            for s in self.mcp_servers:
                if s.transport == "stdio":
                    instruction_text += f"- {s.name}: stdio command `{s.command} {' '.join(s.args)}`\n"
                else:
                    instruction_text += f"- {s.name}: {s.transport} url `{s.url}`\n"

        # When running with --auto-test --test-cmd (e.g. a Python runner script in /workspace),
        # explain the edit -> auto-test -> reflect loop so the model knows how to inspect inputs
        # and produce binary/office artifacts via the runner script.
        auto_test_enabled = bool(self._resolved_cli_flags.get("auto_test"))
        test_cmd = self._resolved_cli_flags.get("test_cmd")
        runner_script = None
        if auto_test_enabled and isinstance(test_cmd, str) and "/workspace/" in test_cmd:
            for tok in shlex.split(test_cmd):
                if tok.startswith("/workspace/") and tok.endswith(".py"):
                    runner_script = tok
                    break
        if auto_test_enabled and runner_script:
            instruction_text += (
                "\n\nExecution Harness Note (Aider auto-test loop):\n"
                f"- You are editing `{runner_script}` in Aider's whole-file edit format.\n"
                f"- Every time you update `{runner_script}`, the harness automatically executes `{test_cmd}`.\n"
                "- If the script exits with a non-zero exit code, its stdout/stderr is returned to you in the next turn for reflection (up to 3 reflection turns).\n"
                "- Recommended workflow:\n"
                "  1. In Turn 1, write Python code into `" + runner_script + "` to inspect `/inputs/` (e.g. read `.docx`/`.xlsx` files using `python-docx`/`openpyxl` or `zipfile`/`xml`), read any needed skills/knowledge, print the extracted text clearly to stdout, and call `sys.exit(1)` so the printed output is fed back to you.\n"
                "  2. Once you see the real extracted facts in the test output, rewrite `" + runner_script + "` to build and save the final required deliverable(s), verify them, and exit with code 0.\n"
                "- Never fabricate facts before reading `/inputs/`; always return the complete updated `" + runner_script + "` using Aider's file block format.\n"
            )
        escaped_instruction = shlex.quote(instruction_text)

        # Determine provider and API key from model name
        if not self.model_name or "/" not in self.model_name:
            raise ValueError("Model name must be in the format provider/model_name")

        provider, model = self.model_name.split("/", 1)

        # Get API key based on provider
        if provider == "openai":
            api_key = self._get_env("OPENAI_API_KEY")
        elif provider == "anthropic":
            api_key = self._get_env("ANTHROPIC_API_KEY")
        else:
            raise ValueError(f"Unsupported provider: {provider}")

        if not api_key:
            raise ValueError(f"No API key found for provider: {provider}")

        env = {
            "AIDER_AUTO_COMMITS": "false",
            "AIDER_DIRTY_COMMITS": "false",
            "AIDER_API_KEY": f"{provider}={api_key}",
        }
        for key in ("OPENAI_API_KEY", "OPENAI_API_BASE", "OPENAI_BASE_URL", "ANTHROPIC_API_KEY"):
            if self._has_env(key):
                env[key] = self._get_env(key)

        cli_flags = self.build_cli_flags()
        extra_flags = (cli_flags + " ") if cli_flags else ""
        restore_flag = "--restore-chat-history " if self._resume else ""

        prep_runner = ""
        runner_arg = ""
        if runner_script:
            q_runner = shlex.quote(runner_script)
            prep_runner = (
                f"mkdir -p /workspace && "
                f"if [ ! -f {q_runner} ]; then printf '#!/usr/bin/env python3\\nraise SystemExit(1)\\n' > {q_runner}; fi; "
            )
            runner_arg = f"{q_runner} "

        await self.exec_as_agent(
            environment,
            command=(
                'if [ -f "$HOME/.local/bin/env" ]; then . "$HOME/.local/bin/env"; fi; '
                f"{prep_runner}"
                "cat > /tmp/aider-model-settings.yml <<EOF\n"
                f"- name: {model}\n"
                "  use_temperature: false\n"
                f"- name: {self.model_name}\n"
                "  use_temperature: false\n"
                "EOF\n"
                "aider --yes --no-pretty "
                "--model-settings-file=/tmp/aider-model-settings.yml "
                "--chat-history-file=/logs/agent/aider.chat.history.md "
                f"{restore_flag}{extra_flags}--model={model} "
                f"--message={escaped_instruction} "
                f"{runner_arg}"
                f"2>&1 | stdbuf -oL tee /logs/agent/aider.txt"
            ),
            env=env,
        )

    def read_final_answer(self) -> str | None:
        from pathlib import Path
        import re
        root = Path(self.logs_dir)
        answer = None
        path = root / 'aider.chat.history.md'
        if path.is_file():
            text = path.read_text()
            turns = list(re.finditer(r'(?m)^####[^\n]*(?:\n####[^\n]*)*\n', text))
            if turns:
                body = text[turns[-1].end():]
                answer = re.split(r'(?m)^> Tokens:|^# aider chat started', body)[0].strip()
        return answer.strip() if isinstance(answer, str) and answer.strip() else None
