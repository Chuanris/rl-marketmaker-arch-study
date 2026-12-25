import os


def output_path(root, folder, name):
    """Path of an output file; creates the folder, which a fresh clone does not have."""
    os.makedirs(os.path.join(root, folder), exist_ok=True)
    return os.path.join(root, folder, name)


def market_config(args, seed):
    """Market configuration for one run, shared by training and evaluation so that they cannot differ."""
    return {'market_env': args.env_type, 'execution_agent': 'rl_agent', 'volume': args.num_lots, 'seed': seed,
            'terminal_time': args.terminal_time, 'time_delta': args.time_delta, 'drop_feature': args.drop_feature,
            'maker_rebate': args.maker_rebate, 'taker_fee': args.taker_fee,
            'market_making': bool(args.bilateral or args.attention or args.attention_v4)}
