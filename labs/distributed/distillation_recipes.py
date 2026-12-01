"""Train a small causal Transformer on a fully enumerable distillation task.

All domains, prompts, and teacher rules are synthetic. CPU, PyTorch, no weights
or data downloads. Run from the repository root; see LLM RL post-training section 12.9.
"""
import argparse
import json
import statistics
from pathlib import Path

import torch
from torch import nn


# (training prefixes, loss, source of teacher probabilities)
RECIPES = {
    "offline-demo": ("greedy-teacher", "forward", "domain"),
    "on-forward": ("student", "forward", "domain"),
    "on-reverse": ("student", "reverse", "domain"),
    "on-sampled": ("student", "score", "domain"),
    "one-specialist": ("student", "reverse", "always-A"),
    "prob-mixture": ("student", "reverse", "arithmetic"),
    "log-mixture": ("student", "reverse", "geometric"),
}
BATCH = 48
LR = 0.006


class Student(nn.Module):
    """Inputs: domain token, starting digit, optionally the first action."""
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(9, 24)  # 2 domains, 3 inputs, 4 actions
        self.position = nn.Embedding(3, 24)
        self.block = nn.TransformerEncoderLayer(24, 4, 48, dropout=0.0, batch_first=True)
        self.head = nn.Linear(24, 4)

    def forward(self, domain, digit, first=None):
        ids = [domain, digit + 2]
        if first is not None:
            ids.append(first + 5)
        ids = torch.stack(ids, dim=1)
        size = ids.size(1)
        states = self.embed(ids) + self.position(torch.arange(size))
        causal = torch.ones(size, size, dtype=torch.bool).triu(diagonal=1)
        return self.head(self.block(states, src_mask=causal)[:, -1]).log_softmax(-1)


def rule(domain, digit, first=None):
    target = (digit + domain + 1) % 3
    if first is None:
        return target
    return torch.where(first == target, (target + domain + 1) % 3, 3)


def distribution(domain, digit, first=None):
    preferred = rule(domain, digit, first)
    q = torch.full((len(domain), 4), 0.04)
    return q.scatter_(1, preferred[:, None], 0.88)


def teacher(route, domain, digit, first=None):
    if route == "domain":
        return distribution(domain, digit, first)
    left = distribution(torch.zeros_like(domain), digit, first)
    if route == "always-A":
        return left
    right = distribution(torch.ones_like(domain), digit, first)
    if route == "arithmetic":
        return (left + right) / 2
    if route == "geometric":
        pooled = (left * right).sqrt()
        return pooled / pooled.sum(-1, keepdim=True)
    raise ValueError(route)


def sample(logp, rng):
    return torch.multinomial(logp.detach().exp(), 1, generator=rng).flatten()


def token_losses(loss, logp, q, action):
    if loss == "forward":
        return (q * (q.log() - logp)).sum(-1)
    if loss == "reverse":
        return (logp.exp() * (logp - q.log())).sum(-1)
    if loss == "score":
        chosen = logp.gather(1, action[:, None]).flatten()
        teacher_chosen = q.log().gather(1, action[:, None]).flatten()
        return (chosen.detach() - teacher_chosen) * chosen
    raise ValueError(loss)


@torch.no_grad()
def evaluate(model):
    # Enumerate 6 prompts and all 4 possible first actions, weighting prompt
    # types equally. Each second-step value is conditioned on a known prefix.
    domain = torch.arange(2).repeat_interleave(3)
    digit = torch.arange(3).repeat(2)
    first_target = rule(domain, digit)
    p0 = model(domain, digit).exp()
    success1 = p0.gather(1, first_target[:, None]).flatten()
    p1_clean = model(domain, digit, first_target).exp()
    target_clean = rule(domain, digit, first_target)
    path_success = success1 * p1_clean.gather(1, target_clean[:, None]).flatten()

    first = torch.arange(4).repeat(6)
    d, x = domain.repeat_interleave(4), digit.repeat_interleave(4)
    bad = first != rule(d, x)
    repair_prob = model(d, x, first).exp()[bad, 3]
    return {"A_path": path_success[:3].mean().item(),
            "B_path": path_success[3:].mean().item(),
            "repair_on_forced_error": repair_prob.mean().item()}


def train(recipe, seed, steps):
    prefixes, loss, route = RECIPES[recipe]
    torch.manual_seed(seed)
    model = Student()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0)
    rng = torch.Generator().manual_seed(seed + 100)
    domain = torch.arange(2).repeat_interleave(3).repeat(BATCH // 6)
    digit = torch.arange(3).repeat(BATCH // 3)
    wrong_prefixes = 0
    history = {}
    for step in range(1, steps + 1):
        p0 = model(domain, digit)
        q0 = teacher(route, domain, digit)
        first = sample(p0, rng) if prefixes == "student" else q0.argmax(-1)
        p1 = model(domain, digit, first)
        q1 = teacher(route, domain, digit, first)
        # Only the score-function estimator needs a sampled second action.
        second = sample(p1, rng) if loss == "score" else None
        objective = (token_losses(loss, p0, q0, first)
                     + token_losses(loss, p1, q1, second)).mean() / 2
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
        wrong_prefixes += (first != rule(domain, digit)).sum().item()
        if step in {1, steps // 2, steps}:
            history[step] = evaluate(model)
    if prefixes == "greedy-teacher":
        assert wrong_prefixes == 0
    return {"seed": seed, "history": history, "final": history[steps],
            "train_error_prefix_rate": wrong_prefixes / (steps * BATCH)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(1)
    runs = {recipe: [train(recipe, seed, args.steps) for seed in args.seeds]
            for recipe in RECIPES}
    report = {"scope": "synthetic six-prompt, two-token task; CPU causal Transformer",
              "torch": str(torch.__version__), "steps": args.steps, "batch": BATCH,
              "lr": LR, "recipes": RECIPES, "runs": runs}
    for recipe, trials in runs.items():
        means = [statistics.mean(t["final"][key] for t in trials)
                 for key in ("A_path", "B_path", "repair_on_forced_error")]
        error_rate = statistics.mean(t["train_error_prefix_rate"] for t in trials)
        print(recipe, *(f"{v:.4f}" for v in [*means, error_rate]))
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
