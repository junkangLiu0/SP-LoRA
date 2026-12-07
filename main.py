"""Command-line entry point for SPLoRA continual learning."""

import argparse
import json
import os

for _variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_variable, '4')

DEFAULTS = dict(
    model_name='spLoRA',
    device='0',
    adaptive_srank=1,
    tau_e=0.8,
    s_rank=None,
    use_gao=False,
    eval_interval=1,
    exname='',
)


def convert(value):
    """Convert a JSON-style command-line value to its Python equivalent."""
    if not isinstance(value, str):
        return value
    if value.lower() in ('true', 'false'):
        return value.lower() == 'true'
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def parse_overrides(values):
    result = {}
    index = 0
    while index < len(values):
        argument = values[index]
        if not argument.startswith('--'):
            raise ValueError(f'Expected --option, got {argument!r}')
        key = argument[2:]
        if '=' in key:
            key, value = key.split('=', 1)
            result[key] = convert(value)
            index += 1
        elif index + 1 < len(values) and not values[index + 1].startswith('--'):
            result[key] = convert(values[index + 1])
            index += 2
        else:
            result[key] = True
            index += 1
    return result


def resolve_args(argv=None):
    parser = argparse.ArgumentParser(description='SPLoRA continual learning')
    parser.add_argument('--config', default='exps/splora/cifar100.json')
    parser.add_argument('--device', default=argparse.SUPPRESS)
    parser.add_argument('--optim', choices=('sgd', 'adam'), default=argparse.SUPPRESS)
    parser.add_argument('--eval_interval', type=int, default=argparse.SUPPRESS)
    namespace, unknown = parser.parse_known_args(argv)
    with open(namespace.config) as handle:
        config = json.load(handle)
    args = {**DEFAULTS, **config, **vars(namespace), **parse_overrides(unknown)}
    name = str(args['model_name']).lower().replace('-', '').replace('_', '')
    if name != 'splora':
        parser.error('This package expects model_name=spLoRA.')
    return args


def main(argv=None):
    from trainer import train

    train(resolve_args(argv))


if __name__ == '__main__':
    main()
