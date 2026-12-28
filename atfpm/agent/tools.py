"""The fixed interface through which another program or a language model may use the agents. The names of the tools and
the arguments are all there is: no tool runs code that it is given."""

from atfpm.agent import features as meta
from atfpm.agent import validation
from atfpm.agent.agents import DatasetAgent, taskId
from atfpm.agent.transfer import PartitionTransfer
from atfpm.data.database import FuzzyDatabase


def profileDataset(database: FuzzyDatabase) -> dict:
    """Aggregates of a database: sizes, density, lengths of the rows, terms and time."""
    return DatasetAgent(PartitionTransfer()).describe(database)


def recommendConfiguration(agent, database, **task):
    """Thresholds, execution setting and expected runtime, without the full run."""
    return agent.recommend(database, **task)


def executeMining(agent, database, **task):
    """The whole experiment, with the approvals that the policy of the agent asks for."""
    return agent.run(database, **task)


def validateMiningResults(database: FuzzyDatabase, family: str, parameters: dict, patterns: dict, neighbours=None) -> dict:
    """An independent check of a result."""
    return validation.validate(database, family, parameters, patterns, neighbours)


def updateLearningRepository(agent, database: FuzzyDatabase, family: str, parameters: dict, execution: dict, run: dict,
                             neighbours=None) -> None:
    """Add a measured run to the experience."""
    agent.learning.record(taskId(database, family, parameters, neighbours), agent._source(database), family, parameters,
                          meta.features(database, family, parameters, neighbours), execution, run)
    agent.configuration.refresh()


TOOLS = {f.__name__: f for f in (profileDataset, recommendConfiguration, executeMining, validateMiningResults,
                                 updateLearningRepository)}
