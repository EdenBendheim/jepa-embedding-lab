"""Check that a bounded synthetic run can resume with identical final state."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from jepa_lab.model import ModelConfig
from jepa_lab.train import train_smoke


def identical_state(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(identical_state(value, right[key]) for key, value in left.items())
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(identical_state(a, b) for a, b in zip(left, right))
    return left == right


def demonstrate_resume(seed=29, *, steps=6, split_at=3):
    if type(seed) is not int or not 0 <= seed <= 2**63 - 128:
        raise ValueError('Use a nonnegative seed at most 2**63 - 128')
    if type(steps) is not int or type(split_at) is not int or not 1 <= split_at < steps <= 32:
        raise ValueError('Use a split inside a run of at most 32 steps')
    config = ModelConfig(rows=4, cols=4, embedding_dim=16, encoder_depth=1)
    with TemporaryDirectory() as working, torch.random.fork_rng(devices=[]):
        folder = Path(working)
        continuous_path, middle, resumed_path = (folder / name for name in ('continuous.pt', 'middle.pt', 'resumed.pt'))
        full = train_smoke(steps=steps, seed=seed, config=config, checkpoint=continuous_path)
        first = train_smoke(steps=split_at, seed=seed, config=config, checkpoint=middle)
        last = train_smoke(steps=steps - split_at, seed=seed, resume=middle, checkpoint=resumed_path)
        continuous = torch.load(continuous_path, map_location='cpu', weights_only=True)
        resumed = torch.load(resumed_path, map_location='cpu', weights_only=True)

    equivalent = {field: identical_state(continuous[field], resumed[field]) for field in
                  ('model', 'optimizer', 'data_rng', 'torch_rng', 'step')}
    equivalent['loss_and_diagnostics_history'] = full['history'] == first['history'] + last['history']
    equivalent['all_checkpoint_fields'] = identical_state(continuous, resumed)
    return dict(seed=seed, steps=steps, split_at=split_at, resumed_from=last['start_step'],
                checks=equivalent, exact_resume=all(equivalent.values()),
                runtime=dict(torch=str(torch.__version__), cpu_threads=torch.get_num_threads()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seed', type=int, default=29)
    cli.add_argument('--steps', type=int, default=6)
    cli.add_argument('--split-at', type=int, default=3)
    args = cli.parse_args()
    torch.set_num_threads(1)
    try:
        result = demonstrate_resume(args.seed, steps=args.steps, split_at=args.split_at)
    except (ValueError, RuntimeError, OSError) as error:
        cli.error(str(error))
    print(json.dumps(result, indent=2))
    if not result['exact_resume']:
        cli.exit(1)


if __name__ == '__main__':
    main()
