"""market_making=True: a bilateral agent starts flat, and its action is the total volume it wants quoted."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from limit_order_book.limit_order_book import LimitOrder
from simulation.market_gym import Market

INACTIVE = np.eye(7, dtype=np.float32)[6]
TWO_LEVELS = np.array([0, .5, .5, 0, 0, 0, 0], dtype=np.float32)


def _market(env='noise', seed=7, **overrides):
    cfg = {'market_env': env, 'execution_agent': 'rl_agent', 'volume': 20, 'seed': seed, 'terminal_time': 150,
           'time_delta': 15, 'drop_feature': None, 'maker_rebate': 2e-4, 'taker_fee': 3e-4, 'market_making': True}
    cfg.update(overrides)
    return Market(cfg)


def _simplex(rng):
    z = np.exp(rng.normal(0, 1.5, (2, 7)))
    z = (z / z.sum(1, keepdims=True)).astype(np.float32)
    return z[0], z[1]


@pytest.mark.parametrize('env', ['noise', 'flow', 'strategic'])
def test_never_quoting_earns_exactly_zero(env):
    market = _market(env)
    for _ in range(3):
        market.reset()
        terminated = False
        while not terminated:
            _, _, terminated, _, info = market.step((INACTIVE, INACTIVE))
        assert info['reward'] == 0
        assert info['volume'] == 0


def test_agent_volume_is_its_net_inventory_for_the_whole_episode():
    market, rng = _market('strategic'), np.random.default_rng(0)
    for _ in range(3):
        market.reset()
        steps, terminated = 0, False
        while not terminated:
            _, _, terminated, _, info = market.step(_simplex(rng))
            steps += 1
            assert info['volume'] == info['net_inventory']
        assert steps == 10
        assert info['volume'] == 0


def test_repeating_an_action_leaves_resting_orders_alone():
    market = _market()
    market.reset()
    agent = market.agents['rl_agent']
    action = (TWO_LEVELS, TWO_LEVELS)
    placed = agent.generate_order(market.lob, 0, action)
    assert sum(o.volume for o in placed) == 20
    agent.update_position_from_message_list(market.lob.process_order_list(placed))
    assert agent.generate_order(market.lob, 0, action) == []


def test_orders_left_behind_by_the_price_are_cancelled():
    market = _market()
    market.reset()
    agent, lob = market.agents['rl_agent'], market.lob
    stale = LimitOrder('rl_agent', 'bid', lob.get_best_price('bid') - 5, 4, 0)      # quoting covers the best 5 prices
    agent.update_position_from_message_list(lob.process_order_list([stale]))
    assert agent.active_volume == 4
    orders = agent.generate_order(lob, 0, (TWO_LEVELS, TWO_LEVELS))
    agent.update_position_from_message_list(lob.process_order_list(orders))
    assert agent.active_volume == 20


def test_liquidation_task_still_starts_with_the_lots_to_sell():
    market = _market(market_making=False)
    market.reset()
    assert market.agents['rl_agent'].volume == 20


@pytest.mark.parametrize('flag', ['bilateral', 'attention', 'attention_v4'])
def test_bilateral_training_uses_market_making_rules_and_keeps_requested_inputs(flag):
    from rl_files.env_config import market_config
    args = dict(env_type='flow', num_lots=20, terminal_time=150, time_delta=15, drop_feature=None, maker_rebate=2e-4,
                taker_fee=3e-4, bilateral=False, attention=False, attention_v4=False)
    assert market_config(SimpleNamespace(**args), seed=3)['market_making'] is False
    cfg = market_config(SimpleNamespace(**{**args, flag: True}), seed=3)
    assert cfg['market_making'] is True
    assert cfg['seed'] == 3
    observation, _ = Market(cfg).reset()
    assert observation.shape == (69,)       # 63 without the drift and order-flow inputs
