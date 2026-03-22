import os
import sys
import argparse
import torch
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="gymnasium.envs.registration")

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from env.wheelloader_env_navigation_euclidean import WheelLoaderTerrainEnv
from env.models.terrains_navigation_euclidean import GravelPile

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback

from custom_sac import CustomSAC
from custom_tqc import CustomTQC
from utils import get_name_from_hp


class SaveEpisodeStatsCallback(BaseCallback):
    def __init__(self, save_path: str, verbose: int = 0):
        super(SaveEpisodeStatsCallback, self).__init__(verbose)
        os.makedirs(save_path, exist_ok=True)
        self.log_path = os.path.join(save_path, "episode_rewards.csv")
        self.cumulative_episode_steps = 0
        self.episode_stats = []

    def _on_training_start(self) -> None:
        if self.verbose > 0:
            print("\033[92m[Callback] 将记录已完成回合的步数累加值及成功/误差信息。\033[0m")

    def _on_step(self) -> bool:
        for i, done in enumerate(self.locals["dones"]):
            if done and "episode" in self.locals["infos"][i]:
                info = self.locals["infos"][i]
                episode_reward = info["episode"]["r"]
                episode_length = info["episode"]["l"]

                success = float(info.get("success", 0.0))
                position_error = float(info.get("position_error", float("inf")))
                orientation_error = float(info.get("orientation_error", float("inf")))

                self.cumulative_episode_steps += episode_length
                self.episode_stats.append(
                    (
                        self.cumulative_episode_steps,
                        episode_reward,
                        episode_length,
                        success,
                        position_error,
                        orientation_error,
                    )
                )
        return True

    def _on_training_end(self) -> None:
        if self.verbose > 0:
            print(f"\033[92m[Callback] 训练结束。正在将 {len(self.episode_stats)} 条回合数据写入文件...\033[0m")

        try:
            with open(self.log_path, "w", newline="") as f:
                f.write("cumulative_steps,reward,episode_length,success,position_error,orientation_error\n")
                for step, reward, length, success, pos_err, ori_err in self.episode_stats:
                    f.write(f"{step},{reward},{length},{success},{pos_err},{ori_err}\n")

            if self.verbose > 0:
                print(f"\033[92m[Callback] 回合数据记录完成。数据已保存到: {self.log_path}\033[0m")
        except Exception as e:
            if self.verbose > 0:
                print(f"\033[91m[Callback] 写入日志文件时发生错误: {e}\033[0m")


def build_model(algo_class, algo, train_env, out_dir, device, args):
    if algo == "tqc":
        actor_learning_rate = 3e-4
        critic_learning_rate = 1e-3
        batch_size = 512
        learning_starts = 30000
        top_quantiles_to_drop_per_net = 2
    else:
        actor_learning_rate = 3e-4
        critic_learning_rate = 1e-3
        batch_size = 256
        learning_starts = 25000
        top_quantiles_to_drop_per_net = None

    buffer_size = int(1e6)
    gamma = 0.99
    tau = 0.005
    policy_kwargs = dict(net_arch=[256, 256])

    common_model_kwargs = dict(
        policy="MlpPolicy",
        env=train_env,
        verbose=1,
        actor_lr=lambda _: actor_learning_rate,
        critic_lr=lambda _: critic_learning_rate,
        buffer_size=buffer_size,
        batch_size=batch_size,
        learning_starts=learning_starts,
        gamma=gamma,
        tau=tau,
        policy_kwargs=policy_kwargs,
        tensorboard_log=os.path.join(out_dir, "tensorboard_logs"),
        device=device,
        aug_ratio=args["aug_ratio"],
        eda_obs_dim=args["eda_obs_dim"],
        use_chain=args["use_chain"],
        v_reg_coef=args["v_reg_coef"],
        p_reg_coef=args["p_reg_coef"],
        history_len=args["history_len"],
        reg_his_idx=args["reg_his_idx"],
    )

    if algo == "tqc":
        model = algo_class(
            top_quantiles_to_drop_per_net=top_quantiles_to_drop_per_net,
            **common_model_kwargs,
        )
    else:
        model = algo_class(
            **common_model_kwargs,
        )

    return model, actor_learning_rate, critic_learning_rate, batch_size


def train_one_seed(args, seed, hp_string_base, env_kwargs, algo, total_timesteps, device):
    algo_class = CustomTQC if algo == "tqc" else CustomSAC

    out_dir = os.path.join(args["out_dir"], hp_string_base, f"seed_{seed}")
    stats_path = os.path.join(out_dir, "vec_normalize.pkl")

    print(f"\033[96m[配置] 当前随机种子: {seed}\033[0m")
    print(f"\033[96m[配置] 训练结果将保存到: {out_dir}\033[0m")
    os.makedirs(out_dir, exist_ok=True)

    train_env = make_vec_env(
        WheelLoaderTerrainEnv,
        n_envs=args["num_env"],
        seed=seed,
        vec_env_cls=SubprocVecEnv,
        env_kwargs=dict(env_kwargs, headless=True),
    )
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    eval_env = make_vec_env(
        WheelLoaderTerrainEnv,
        n_envs=max(1, args["num_env"] // 2),
        seed=seed + 1000,
        vec_env_cls=SubprocVecEnv,
        env_kwargs=dict(env_kwargs, headless=True),
    )
    eval_env = VecNormalize(eval_env, training=False, norm_reward=False, norm_obs=True, clip_obs=10.0)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(out_dir, "best_model"),
        log_path=os.path.join(out_dir, "eval_logs"),
        eval_freq=max(50000 // args["num_env"], 1),
        n_eval_episodes=5,
        deterministic=True,
        render=False,
    )

    save_stats_callback = SaveEpisodeStatsCallback(save_path=out_dir, verbose=1)
    callback_list = CallbackList([eval_callback, save_stats_callback])

    model, _, _, _ = build_model(algo_class, algo, train_env, out_dir, device, args)

    print("\033[92m[INFO] 开始训练...\033[0m")
    model.learn(total_timesteps=total_timesteps, callback=callback_list)

    model.save(os.path.join(out_dir, "final_model"))
    train_env.save(stats_path)
    print(f"\033[92m[INFO] 最终模型已保存。归一化统计数据已保存到 {stats_path}\033[0m")

    train_env.close()
    eval_env.close()


def eval_one_model(args, algo, env_kwargs):
    if not args["load"]:
        raise ValueError("评估模式下必须使用 --load 提供已训练模型的目录路径。")

    model_path = os.path.join(args["load"], "best_model", "best_model.zip")
    stats_path_eval = os.path.join(args["load"], "vec_normalize.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"在路径 {model_path} 中找不到模型文件。")
    if not os.path.exists(stats_path_eval):
        raise FileNotFoundError(f"在路径 {stats_path_eval} 中找不到 'vec_normalize.pkl'。")

    print(f"\033[94m[INFO] 从以下路径加载模型: {model_path}\033[0m")
    print(f"\033[94m[INFO] 从以下路径加载归一化统计数据: {stats_path_eval}\033[0m")

    eval_env_vis = make_vec_env(
        WheelLoaderTerrainEnv,
        n_envs=1,
        env_kwargs=dict(env_kwargs, headless=False, render_mode="human"),
    )
    eval_env_vis = VecNormalize.load(stats_path_eval, eval_env_vis)
    eval_env_vis.training = False
    eval_env_vis.norm_reward = False

    if algo == "tqc":
        model = CustomTQC.load(
            model_path,
            env=eval_env_vis,
            actor_lr=lambda _: 0.0,
            critic_lr=lambda _: 0.0,
        )
    else:
        model = CustomSAC.load(
            model_path,
            env=eval_env_vis,
            actor_lr=lambda _: 0.0,
            critic_lr=lambda _: 0.0,
        )

    print("\033[92m[INFO] 开始可视化评估...\033[0m")
    obs = eval_env_vis.reset()

    for _ in range(5000):
        action, _states = model.predict(obs, deterministic=True)
        obs, rewards, dones, info = eval_env_vis.step(action)
        if dones.any():
            print("一个 episode 结束，重置环境。")
            obs = eval_env_vis.reset()

    eval_env_vis.close()


def main():
    ap = argparse.ArgumentParser(description="训练/评估装载机自主卸载导航任务，支持 SAC / TQC + Mirror-EDA + CHAIN")

    ap.add_argument("--out-dir", type=str, default="results/Custom_RL_Nav_Global")
    ap.add_argument("--load", default=None, type=str)
    ap.add_argument("--train", default=False, action="store_true")
    ap.add_argument("--num-env", type=int, default=4)

    ap.add_argument("--algo", type=str, default="tqc", choices=["sac", "tqc"], help="选择算法：sac 或 tqc")

    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5], help="训练随机种子列表")
    ap.add_argument("--aug-ratio", type=int, default=2, help="Mirror EDA比例: 0=0%%, 1=100%%, 2=50%%, 3=75%%, 4=25%%")
    ap.add_argument("--eda-obs-dim", type=int, default=9, help="前多少维是几何观测，默认 9")
    ap.add_argument("--use-chain", default=False, action="store_true")
    ap.add_argument("--v-reg-coef", type=float, default=0.1)
    ap.add_argument("--p-reg-coef", type=float, default=5e-4)
    ap.add_argument("--history-len", type=int, default=8)
    ap.add_argument("--reg-his-idx", type=int, default=2)

    args = vars(ap.parse_args())
    algo = args["algo"].lower()

    total_timesteps = 1000000

    if algo == "tqc":
        actor_learning_rate = 3e-4
        batch_size = 512
    else:
        actor_learning_rate = 3e-4
        batch_size = 256

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\033[96m[配置] 使用设备: {device}\033[0m")
    print(f"\033[96m[配置] 训练算法: {algo.upper()}\033[0m")

    env_kwargs = {
        "terrain_model": GravelPile,
        "terrain_model_kwargs": {"terrain_size": 45.0, "element_size": 0.22},
    }

    hp_string = get_name_from_hp(
        algo=algo,
        lr=actor_learning_rate,
        batch_size=batch_size,
        aug=args["aug_ratio"],
        chain=args["use_chain"],
        vreg=args["v_reg_coef"],
        preg=args["p_reg_coef"],
    )

    if args["train"]:
        for seed in args["seeds"]:
            train_one_seed(args, seed, hp_string, env_kwargs, algo, total_timesteps, device)
    else:
        eval_one_model(args, algo, env_kwargs)


if __name__ == "__main__":
    main()








# import os
# import sys
# import argparse
# import torch
# import warnings
#
# warnings.filterwarnings("ignore", category=UserWarning, module="gymnasium.envs.registration")
#
# project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# sys.path.insert(0, project_root)
#
# from env.wheelloader_env_navigation_euclidean import WheelLoaderTerrainEnv
# from env.models.terrains_navigation_euclidean import GravelPile
#
# from stable_baselines3.common.env_util import make_vec_env
# from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
# from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback
#
# from custom_sac import CustomSAC
# from custom_tqc import CustomTQC
# from utils import get_name_from_hp
#
#
# class SaveEpisodeStatsCallback(BaseCallback):
#     def __init__(self, save_path: str, verbose: int = 0):
#         super(SaveEpisodeStatsCallback, self).__init__(verbose)
#         os.makedirs(save_path, exist_ok=True)
#         self.log_path = os.path.join(save_path, "episode_rewards.csv")
#         self.cumulative_episode_steps = 0
#         self.episode_stats = []
#
#     def _on_training_start(self) -> None:
#         if self.verbose > 0:
#             print("\033[92m[Callback] 将记录已完成回合的步数累加值。\033[0m")
#
#     def _on_step(self) -> bool:
#         for i, done in enumerate(self.locals["dones"]):
#             if done and "episode" in self.locals["infos"][i]:
#                 episode_reward = self.locals["infos"][i]["episode"]["r"]
#                 episode_length = self.locals["infos"][i]["episode"]["l"]
#
#                 self.cumulative_episode_steps += episode_length
#                 self.episode_stats.append(
#                     (self.cumulative_episode_steps, episode_reward, episode_length)
#                 )
#         return True
#
#     def _on_training_end(self) -> None:
#         if self.verbose > 0:
#             print(f"\033[92m[Callback] 训练结束。正在将 {len(self.episode_stats)} 条回合数据写入文件...\033[0m")
#
#         try:
#             with open(self.log_path, "w", newline="") as f:
#                 f.write("cumulative_steps,reward,episode_length\n")
#                 for step, reward, length in self.episode_stats:
#                     f.write(f"{step},{reward},{length}\n")
#
#             if self.verbose > 0:
#                 print(f"\033[92m[Callback] 回合数据记录完成。数据已保存到: {self.log_path}\033[0m")
#         except Exception as e:
#             if self.verbose > 0:
#                 print(f"\033[91m[Callback] 写入日志文件时发生错误: {e}\033[0m")
#
#
# def main():
#     ap = argparse.ArgumentParser(description="训练/评估装载机自主卸载导航任务，支持 SAC / TQC + Mirror-EDA + CHAIN")
#
#     ap.add_argument("--out-dir", type=str, default="results/Custom_RL_Nav_Global")
#     ap.add_argument("--load", default=None, type=str)
#     ap.add_argument("--train", default=False, action="store_true")
#     ap.add_argument("--num-env", type=int, default=4)
#
#     ap.add_argument("--algo", type=str, default="tqc", choices=["sac", "tqc"], help="选择算法：sac 或 tqc")
#
#     ap.add_argument("--aug-ratio", type=int, default=2, help="Mirror EDA比例: 0=0%%, 1=100%%, 2=50%%, 3=75%%, 4=25%%")
#     ap.add_argument("--eda-obs-dim", type=int, default=9, help="前多少维是几何观测，默认 9")
#     ap.add_argument("--use-chain", default=False, action="store_true")
#     ap.add_argument("--v-reg-coef", type=float, default=0.05)
#     ap.add_argument("--p-reg-coef", type=float, default=1e-4)
#     ap.add_argument("--history-len", type=int, default=8)
#     ap.add_argument("--reg-his-idx", type=int, default=2)
#
#     args = vars(ap.parse_args())
#     algo = args["algo"].lower()
#
#     total_timesteps = 1000000
#
#     if algo == "tqc":
#         actor_learning_rate = 3e-4
#         critic_learning_rate = 1e-3
#         batch_size = 512
#         learning_starts = 30000
#         top_quantiles_to_drop_per_net = 2
#     else:
#         actor_learning_rate = 3e-4
#         critic_learning_rate = 1e-3
#         batch_size = 256
#         learning_starts = 25000
#         top_quantiles_to_drop_per_net = None
#
#     buffer_size = int(1e6)
#     gamma = 0.99
#     tau = 0.005
#     policy_kwargs = dict(net_arch=[256, 256])
#
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     print(f"\033[96m[配置] 使用设备: {device}\033[0m")
#     print(f"\033[96m[配置] 训练算法: {algo.upper()}\033[0m")
#
#     env_kwargs = {
#         "terrain_model": GravelPile,
#         "terrain_model_kwargs": {"terrain_size": 45.0, "element_size": 0.22},
#     }
#
#     hp_string = get_name_from_hp(
#         algo=algo,
#         lr=actor_learning_rate,
#         batch_size=batch_size,
#         aug=args["aug_ratio"],
#         chain=args["use_chain"],
#         vreg=args["v_reg_coef"],
#         preg=args["p_reg_coef"],
#     )
#
#     out_dir = os.path.join(args["out_dir"], hp_string)
#     stats_path = os.path.join(out_dir, "vec_normalize.pkl")
#
#     algo_class = CustomTQC if algo == "tqc" else CustomSAC
#
#     if args["train"]:
#         print(f"\033[96m[配置] 训练结果将保存到: {out_dir}\033[0m")
#         os.makedirs(out_dir, exist_ok=True)
#
#         train_env = make_vec_env(
#             WheelLoaderTerrainEnv,
#             n_envs=args["num_env"],
#             seed=0,
#             vec_env_cls=SubprocVecEnv,
#             env_kwargs=dict(env_kwargs, headless=True),
#         )
#         train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
#
#         eval_env = make_vec_env(
#             WheelLoaderTerrainEnv,
#             n_envs=max(1, args["num_env"] // 2),
#             seed=1000,
#             vec_env_cls=SubprocVecEnv,
#             env_kwargs=dict(env_kwargs, headless=True),
#         )
#         eval_env = VecNormalize(eval_env, training=False, norm_reward=False, norm_obs=True, clip_obs=10.0)
#
#         eval_callback = EvalCallback(
#             eval_env,
#             best_model_save_path=os.path.join(out_dir, "best_model"),
#             log_path=os.path.join(out_dir, "eval_logs"),
#             eval_freq=max(50000 // args["num_env"], 1),
#             n_eval_episodes=5,
#             deterministic=True,
#             render=False,
#         )
#
#         save_stats_callback = SaveEpisodeStatsCallback(save_path=out_dir, verbose=1)
#         callback_list = CallbackList([eval_callback, save_stats_callback])
#
#         common_model_kwargs = dict(
#             policy="MlpPolicy",
#             env=train_env,
#             verbose=1,
#             actor_lr=lambda _: actor_learning_rate,
#             critic_lr=lambda _: critic_learning_rate,
#             buffer_size=buffer_size,
#             batch_size=batch_size,
#             learning_starts=learning_starts,
#             gamma=gamma,
#             tau=tau,
#             policy_kwargs=policy_kwargs,
#             tensorboard_log=os.path.join(out_dir, "tensorboard_logs"),
#             device=device,
#             aug_ratio=args["aug_ratio"],
#             eda_obs_dim=args["eda_obs_dim"],
#             use_chain=args["use_chain"],
#             v_reg_coef=args["v_reg_coef"],
#             p_reg_coef=args["p_reg_coef"],
#             history_len=args["history_len"],
#             reg_his_idx=args["reg_his_idx"],
#         )
#
#         if algo == "tqc":
#             model = algo_class(
#                 top_quantiles_to_drop_per_net=top_quantiles_to_drop_per_net,
#                 **common_model_kwargs,
#             )
#         else:
#             model = algo_class(
#                 **common_model_kwargs,
#             )
#
#         print("\033[92m[INFO] 开始训练...\033[0m")
#         model.learn(total_timesteps=total_timesteps, callback=callback_list)
#
#         model.save(os.path.join(out_dir, "final_model"))
#         train_env.save(stats_path)
#         print(f"\033[92m[INFO] 最终模型已保存。归一化统计数据已保存到 {stats_path}\033[0m")
#
#         train_env.close()
#         eval_env.close()
#
#     else:
#         if not args["load"]:
#             raise ValueError("评估模式下必须使用 --load 提供已训练模型的目录路径。")
#
#         model_path = os.path.join(args["load"], "best_model", "best_model.zip")
#         stats_path_eval = os.path.join(args["load"], "vec_normalize.pkl")
#
#         if not os.path.exists(model_path):
#             raise FileNotFoundError(f"在路径 {model_path} 中找不到模型文件。")
#         if not os.path.exists(stats_path_eval):
#             raise FileNotFoundError(f"在路径 {stats_path_eval} 中找不到 'vec_normalize.pkl'。")
#
#         print(f"\033[94m[INFO] 从以下路径加载模型: {model_path}\033[0m")
#         print(f"\033[94m[INFO] 从以下路径加载归一化统计数据: {stats_path_eval}\033[0m")
#
#         eval_env_vis = make_vec_env(
#             WheelLoaderTerrainEnv,
#             n_envs=1,
#             env_kwargs=dict(env_kwargs, headless=False, render_mode="human"),
#         )
#         eval_env_vis = VecNormalize.load(stats_path_eval, eval_env_vis)
#         eval_env_vis.training = False
#         eval_env_vis.norm_reward = False
#
#         if algo == "tqc":
#             model = CustomTQC.load(
#                 model_path,
#                 env=eval_env_vis,
#                 actor_lr=lambda _: 0.0,
#                 critic_lr=lambda _: 0.0,
#             )
#         else:
#             model = CustomSAC.load(
#                 model_path,
#                 env=eval_env_vis,
#                 actor_lr=lambda _: 0.0,
#                 critic_lr=lambda _: 0.0,
#             )
#
#         print("\033[92m[INFO] 开始可视化评估...\033[0m")
#         obs = eval_env_vis.reset()
#
#         for _ in range(5000):
#             action, _states = model.predict(obs, deterministic=True)
#             obs, rewards, dones, info = eval_env_vis.step(action)
#             if dones.any():
#                 print("一个 episode 结束，重置环境。")
#                 obs = eval_env_vis.reset()
#
#         eval_env_vis.close()
#
#
# if __name__ == "__main__":
#     main()
