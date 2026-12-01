"""Two-process, CPU-only OPD gradient check with frozen domain teachers.

Run from the repository root with torchrun --standalone --nproc-per-node=2
labs/distributed/distillation_lab.py. All distributions have four tokens.
"""
import argparse
import json
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


DTYPE = torch.float64
LR = 0.125
# Specialists add a bonus to a different continuation of the current token.
TEACHER_OFFSET = {"math": 1, "code": 2}


def teacher_logp(domain, state):
    logits = torch.zeros(4, dtype=DTYPE)
    logits[(state + TEACHER_OFFSET[domain]) % 4] = 2.0
    return logits.log_softmax(0)


@torch.no_grad()
def rollout(snapshot, rank, version):
    """Sample from exactly the same probability law that supplies old_logp."""
    lengths = (((1, 1), (2, 3)), ((0, 0), (1, 3)))[version][rank]
    rng = torch.Generator().manual_seed(8000 + 100 * version + rank)
    records = []
    for prompt, (domain, length) in enumerate(zip(("math", "code"), lengths)):
        state = (rank + prompt) % 4
        for position in range(length):
            logp = snapshot[state].log_softmax(0)
            action = torch.multinomial(logp.exp(), 1, generator=rng).item()
            records.append((domain, state, action, logp[action].item(),
                            version, rank, prompt, position))
            state = action
    return records


def local_loss(model, records, version):
    """Unnormalized local surrogate. Empty input still visits DDP forward."""
    states = torch.tensor([r[1] for r in records], dtype=torch.long)
    actions = torch.tensor([r[2] for r in records], dtype=torch.long)
    logp = model(states).log_softmax(-1).gather(1, actions[:, None]).flatten()
    gaps = []
    for domain, state, action, old, sample_version, *_ in records:
        if sample_version != version:
            raise ValueError("This synchronous experiment requires a fresh rollout")
        gaps.append(old - teacher_logp(domain, state)[action].item())
    # The sampled coefficient is a constant for this gradient step.
    return (logp * torch.tensor(gaps, dtype=DTYPE)).sum()


@torch.no_grad()
def score_gradient(snapshot, records):
    """Serial reference from d log softmax = one_hot(action) - prob."""
    out = torch.zeros_like(snapshot)
    for domain, state, action, old, *_ in records:
        prob = snapshot[state].softmax(0)
        torch.testing.assert_close(prob[action].log(), torch.tensor(old, dtype=DTYPE))
        score = -prob
        score[action] += 1
        out[state] += (old - teacher_logp(domain, state)[action]) * score
    return out


def run():
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 2:
        raise ValueError("Launch exactly two workers")
    table = torch.nn.Embedding(4, 4, dtype=DTYPE)
    with torch.no_grad():
        table.weight.copy_(torch.tensor([[0.3, -0.5, 0.4, 0.1],
                                         [-0.2, 0.7, 0.1, 0.2],
                                         [0.2, 0.3, -0.2, 0.6],
                                         [0.1, -0.5, 0.4, 0.2]], dtype=DTYPE))
    learner = DDP(table)
    optimizer = torch.optim.SGD(learner.parameters(), lr=LR)
    reports = []
    for version in range(2):
        snapshot = table.weight.detach().clone()
        records = rollout(snapshot, rank, version)
        count = torch.tensor(len(records), dtype=torch.long)
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
        optimizer.zero_grad(set_to_none=True)
        loss_sum = local_loss(learner, records, version)
        (loss_sum * (world / count.item())).backward()

        # Collect tiny fixtures for validation only. The training reduction
        # above does not need to gather raw trajectories on each worker.
        shards = [None] * world
        dist.all_gather_object(shards, records)
        reference = sum(score_gradient(snapshot, shard) for shard in shards) / count
        grad_error = (table.weight.grad - reference).abs().max().item()
        torch.testing.assert_close(table.weight.grad, reference, rtol=0, atol=1e-12)

        wrong = sum(score_gradient(snapshot, shard) / max(1, len(shard))
                    for shard in shards) / world
        wrong_error = (wrong - reference).abs().max().item()
        assert wrong_error > 1e-5, "Negative control failed to distinguish the reductions"

        optimizer.step()
        expected = snapshot - LR * reference
        torch.testing.assert_close(table.weight, expected, rtol=0, atol=1e-12)
        reports.append({"version": version, "valid_tokens": [len(s) for s in shards],
                        "gradient_max_error": grad_error,
                        "update_max_error": (table.weight.detach() - expected).abs().max().item(),
                        "local_mean_negative_control": wrong_error})
    return {"scope": "two CPU/Gloo DDP learners, four-token bigram student, hard-routed fixed teacher tables",
            "torch": str(torch.__version__), "seed_base": 8000, "steps": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        result = run()
        if dist.get_rank() == 0:
            report = json.dumps(result, indent=2)
            print(report)
            if args.output:
                args.output.parent.mkdir(exist_ok=True, parents=True)
                args.output.write_text(report + "\n", encoding="utf-8")
    finally:
        dist.destroy_process_group()
