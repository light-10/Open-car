mport gymnasium as gym
import pybullet_envs_gymnasium  # Required for PyBullet environments
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize, VecTransposeImage
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
import time

Environment ID and number of parallel environments
env_id = "CarRacing-v3"
num_envs = 8  # More environments = faster training

Create and wrap the environment
env = make_vec_env(env_id, n_envs=num_envs)
env = VecTransposeImage(env)  # Convert (H, W, C) -> (C, H, W) for CNN compatibility
env = VecNormalize(env, norm_obs=True, norm_reward=True)

Define the PPO model with CnnPolicy
model = PPO(
    "CnnPolicy",
    env,
    verbose=1,
    learning_rate=3e-4,
    n_steps=1024,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    tensorboard_log="./car_racing_tensorboard/",
    device="cuda",
    policy_kwargs={"normalize_images": False},  # ✅ FIXED
)

Evaluation and checkpoint callbacks
eval_callback = EvalCallback(
    env,
    best_model_save_path="./best_model/",
    log_path="./logs/",
    eval_freq=10_000,  # Evaluate every 10k steps
    deterministic=True,
    render=False,
)

checkpoint_callback = CheckpointCallback(
    save_freq=20_000,  # Save model every 20k steps
    save_path="./checkpoints/",
    name_prefix="car_racing_ppo",
)

Start training
print("🚀 Starting fresh training...")
start_time = time.time()

total_timesteps = 1_000_000
model.learn(total_timesteps=total_timesteps, callback=[eval_callback, checkpoint_callback])

end_time = time.time()

Save final model and environment normalization stats
model.save("car_racing_ppo_final2")
env.save("car_racing_env_normalize_final2.pkl")

print(f"🎉 Training complete in {round((end_time - start_time) / 3600, 2)} hours! Final model saved as 'car_racing_ppo_final'.")
import gymnasium as gym
import pybullet_envs_gymnasium  # Required for PyBullet environments
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

--------------------------
✅ TESTING THE TRAINED MODEL
--------------------------
Create the environment with a larger number of steps
env_id = "CarRacing-v3"
env = gym.make(env_id, render_mode="human", max_episode_steps=5000)  # Set max_episode_steps to 5000

Wrap it in a DummyVecEnv to make it compatible with VecNormalize
env = DummyVecEnv([lambda: env])

Load the trained model and environment normalization
env = VecNormalize.load("car_racing_env_normalize_final.pkl", env)  # Load the normalization
model = PPO.load("car_racing_ppo_final", device="cuda")  # Force to run on CPU

Run the trained model for a test episode
obs = env.reset()
done = False
steps = 0

Start the episode and render in human mode
while not done:  # No need to limit steps manually anymore
    action, _states = model.predict(obs)
    obs, reward, done, info = env.step(action)  # Unpack only 4 values (removed truncated)
    env.render()
    steps += 1

env.close()

print(f"🎮 Test episode complete after {steps} steps. Rendering finished.")
