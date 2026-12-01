"""Synchronize replicated LoRA parameters at optimizer-step boundaries."""
import torch
import torch.distributed as dist


@torch.no_grad()
def broadcast_adapter(trainable):
    for _, parameter in trainable:
        dist.broadcast(parameter, src=0)


@torch.no_grad()
def average_adapter_gradients(trainable):
    # train_rl multiplies each local weighted loss by world / global_weight.
    # The average below gives the gradient of the global weighted mean.
    world = dist.get_world_size()
    for name, parameter in trainable:
        if parameter.grad is None:
            raise RuntimeError(f"LoRA parameter did not participate in backward: {name}")
        dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
        parameter.grad.div_(world)


if __name__ == "__main__":
    import os
    from datetime import timedelta
    device = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(seconds=120))
    rank = dist.get_rank()
    assert dist.get_world_size() == 2
    p = torch.nn.Parameter(torch.full((1,), float(rank), device=f"cuda:{device}"))
    broadcast_adapter([("probe", p)])
    (p * (rank+1)).sum().backward()
    average_adapter_gradients([("probe", p)])
    assert p.item() == 0.0 and p.grad.item() == 1.5
    dist.destroy_process_group()
