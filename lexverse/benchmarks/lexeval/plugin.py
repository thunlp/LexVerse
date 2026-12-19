from __future__ import annotations

from pathlib import Path

from lexverse.benchmarks.plugin import BenchmarkPlugin
from lexverse.benchmarks.lexeval import UPSTREAM as LEXEVAL

from .verifier import LexEvalAggregator, LexEvalVerifier
from .tasks import LexEvalImporter, LexEvalLoader


class LexEvalPlugin(BenchmarkPlugin):
    name = "lexeval"
    supported_agents = frozenset({"static", "vanilla", "external"})
    default_agent = "static"
    upstream = LEXEVAL
    source_version = LEXEVAL.commit
    catalog_path = Path(__file__).with_name("catalog.yaml")

    def create_importer(self, config=None):
        config = config or {}
        return LexEvalImporter(
            offline=config.get("offline", False), catalog=self.load_catalog(),
            few_shot_path=Path(config["few_shot_path"]) if config.get("few_shot_path") else None,
        )

    def task_inputs(self, config, task_types):
        loader = LexEvalLoader(offline=True)
        paths = {kind: loader.task_file(kind) for kind in task_types}
        if config.benchmark.get("few_shot_path"):
            fs_path = Path(config.benchmark["few_shot_path"])
            if fs_path.is_dir():
                for kind in task_types:
                    resolved = loader.resolve_few_shot_file(kind, fs_path)
                    if resolved is not None:
                        paths[f"few_shot:{kind}"] = resolved
            else:
                paths["few_shot"] = fs_path
        return paths

    def create_verifier(self, config=None):
        config = config or {}
        return LexEvalVerifier(offline=config.get("offline", False))

    def create_aggregator(self):
        return LexEvalAggregator()

    def validate_model_config(self, bench, models, modern):
        from lexverse.config import ConfigError
        super().validate_model_config(bench, models, modern)
        if modern and models.verifiers:
            raise ConfigError("this benchmark uses its native scorer without models.verifiers")

PLUGIN = LexEvalPlugin()
