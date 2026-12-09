"""Compare random replay and sequential pointers with identical EMA updates."""

from copy import deepcopy

import torch

from dl_complexity.coding import ReplayPrequential, prepare_replay, replay_streams
from prequential_demo import DemoConfig, fit, make_data, make_learner


def run(config, policy):
    learner = make_learner(config)
    ema = deepcopy(learner.model).eval().requires_grad_(False)

    def update(state, x, y, replay_x, replay_y):
        for batch, labels in ((x, y), (replay_x, replay_y)):
            fit(state, batch, labels, 1)
            for average, weight in zip(ema.parameters(), state.model.parameters()):
                average.lerp_(weight.detach(), 0.1)

    ledger = prepare_replay(
        *make_data(config),
        model_factory=lambda: learner,
        update=update,
        predict_logits=lambda state, x: ema(x),
        n_classes=2,
        replay_size=1,
        replay_policy=policy,
        seed=config.seed,
    )
    return ReplayPrequential(unit="bits").estimate(inputs=ledger).primary.value.item()


if __name__ == "__main__":
    torch.set_num_threads(1)
    config = DemoConfig()
    print("Random + EMA (bits):", run(config, None))
    print("Stream + EMA (bits):", run(config, replay_streams(1, seed=config.seed)))
