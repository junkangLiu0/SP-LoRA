"""Model registration for the standalone SPLoRA release."""


def get_model(model_name, args):
    if model_name.lower().replace('-', '').replace('_', '') != 'splora':
        raise ValueError(f'Unknown model: {model_name}')
    from methods.splora import Learner

    return Learner(args)
