import jax
import torch
import inference as inf

args = inf.parse_args()
torch.manual_seed(args.seed)
runner = inf.build_runner(args.checkpoint, args.device)
policy = runner.get_inference_policy(device=args.device)
cfg = inf.registry.get_default_config(inf.ENV_NAME)
inf.apply_mjx_overrides_to_playground_cfg(cfg)
env = inf.registry.load(inf.ENV_NAME, config=cfg)
reset, step = jax.jit(env.reset), jax.jit(env.step)
grasps = successes = 0
for i in range(args.episodes):
    _, reward, grasp, success, error = inf.rollout_single_episode(
        env, policy, jax.random.PRNGKey(args.seed + i), cfg.episode_length,
        isinstance(env.observation_size, dict), jit_reset=reset, jit_step=step,
        cube_x=None, cube_y=None, obs_noise=0.0)
    grasps += int(grasp)
    successes += int(success)
    print(i + 1, float(reward), bool(grasp), bool(success), float(error))
print(f"grasps={grasps}/{args.episodes} SR={successes}/{args.episodes}")
