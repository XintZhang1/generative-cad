"""CPU-only residual candidate policy for a civil pipe-passage work order."""

import torch
from torch import nn
from torch.nn import functional as F


TASKS = (
    "ROUTE.ballast",
    "ROUTE.service_water",
    "PRIORITY.trim_transfer",
    "PRIORITY.wash_release",
)
SERVICES = ("ballast", "service_water")
FORMAT = "passage-branch-policy/1"


def features(engine, context, actions):
    """Only current context and proposed next tokens are visible at decision time."""
    if (
        engine.device.type != "cpu"
        or "passage" not in context[: context.index("KERNEL")]
    ):
        raise ValueError("The adapter is scoped to CPU passage actions")
    if not actions or any(
        not action or any(t not in engine.lookup for t in action) for action in actions
    ):
        raise ValueError("Expected nonempty in-vocabulary generated actions")
    task, kernel = (
        context[: context.index("KERNEL")],
        context[context.index("KERNEL") + 1 : context.index("HISTORY")],
    )
    if context[-1] != "HISTORY":
        raise ValueError("This return policy was trained only for the first branch")
    intents = [t for t in task if t in TASKS]
    if len(intents) != 1:
        raise ValueError(
            "Exactly one route request or commissioning priority is required"
        )
    bindings = {}
    for i in range(len(kernel) - 2):
        if kernel[i] == "ROUTE" and kernel[i + 1].startswith("ROLE."):
            bindings[kernel[i + 2]] = kernel[i + 1].removeprefix("ROLE.")
    tags = torch.zeros((len(actions), len(TASKS) + len(SERVICES) + 1))
    for i, action in enumerate(actions):
        tags[i, TASKS.index(intents[0])] = 1
        # Resolve visible route endpoints, preserving the operation's operand positions.
        ref = (
            action[1]
            if action[0] == "OP.locate_crossing" and len(action) > 1
            else (
                action[2] if action[0] == "OP.cut_passage" and len(action) > 2 else None
            )
        )
        role = bindings.get(ref)
        slot = SERVICES.index(role) if role in SERVICES else len(SERVICES)
        tags[i, len(TASKS) + slot] = 1
    with torch.no_grad():
        scores, states = engine.score_actions_with_states(context, actions)
        if any(state is None for state in states):
            raise ValueError("Candidate cannot be scored by the compact decoder")
        last = F.normalize(torch.stack(states))
        base = torch.tensor(scores)
    if not torch.isfinite(base).all():
        raise ValueError("Candidate cannot be scored by the compact decoder")
    return torch.cat((last, tags), dim=1), base


class BranchAdapter(nn.Module):
    def __init__(self, width=384, interactions=False):
        super().__init__()
        self.width = width
        self.interactions = interactions
        channels = len(TASKS) * (len(SERVICES) + 1) if interactions else 0
        self.representation = nn.Sequential(
            nn.Linear(width + len(TASKS) + len(SERVICES) + 1 + channels, 32), nn.Tanh()
        )
        self.preference = nn.Linear(32, 1, bias=False)
        self.transition = nn.Linear(32, 4)
        nn.init.zeros_(self.preference.weight)

    def forward(self, x, base):
        if self.interactions:
            intent = x[:, self.width : self.width + len(TASKS)]
            binding = x[:, self.width + len(TASKS) :]
            pairs = intent.unsqueeze(2) * binding.unsqueeze(1)
            x = torch.cat((x, pairs.flatten(1)), dim=1)
        z = self.representation(x)
        return base + self.preference(z).squeeze(-1), self.transition(z)

    @torch.no_grad()
    def scores(self, engine, context, actions):
        x, base = features(engine, context, actions)
        return self(x, base)[0].tolist()


def load_adapter(path, checkpoint_sha256):
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if (
        artifact.get("format") != FORMAT
        or artifact.get("decoder_sha256") != checkpoint_sha256
    ):
        raise ValueError("Adapter/compact checkpoint identity mismatch")
    adapter = BranchAdapter(artifact["width"], artifact.get("interactions", False))
    adapter.load_state_dict(artifact["weights"])
    return adapter.eval()
