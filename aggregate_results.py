import os
import csv
import math
import argparse
import numpy as np


def read_episode_rewards(csv_path):
    rewards = []
    steps = []
    lengths = []
    successes = []
    position_errors = []
    orientation_errors = []

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            steps.append(float(row["cumulative_steps"]))
            rewards.append(float(row["reward"]))
            lengths.append(float(row["episode_length"]))

            successes.append(float(row["success"]) if "success" in row else 0.0)
            position_errors.append(float(row["position_error"]) if "position_error" in row else float("inf"))
            orientation_errors.append(float(row["orientation_error"]) if "orientation_error" in row else float("inf"))

    return (
        np.array(steps, dtype=np.float64),
        np.array(rewards, dtype=np.float64),
        np.array(lengths, dtype=np.float64),
        np.array(successes, dtype=np.float64),
        np.array(position_errors, dtype=np.float64),
        np.array(orientation_errors, dtype=np.float64),
    )


def compute_seed_metric(csv_path, metric="last10_mean"):
    steps, rewards, lengths, successes, position_errors, orientation_errors = read_episode_rewards(csv_path)

    if len(rewards) == 0:
        raise ValueError(f"{csv_path} 中没有有效 episode 数据。")

    if metric == "last":
        return float(rewards[-1])
    elif metric == "last10_mean":
        k = min(10, len(rewards))
        return float(np.mean(rewards[-k:]))
    elif metric == "last20_mean":
        k = min(20, len(rewards))
        return float(np.mean(rewards[-k:]))
    elif metric == "best":
        return float(np.max(rewards))
    else:
        raise ValueError(f"未知 metric: {metric}")


def confidence_interval_95(values):
    values = np.array(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    n = len(values)

    if n == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")

    mean = np.mean(values)
    std = np.std(values, ddof=1) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 0 else 0.0

    t_critical = 2.776 if n == 5 else 1.96
    ci_half = t_critical * se
    return mean, std, mean - ci_half, mean + ci_half


def rolling_mean(arr, window):
    arr = np.asarray(arr, dtype=np.float64)
    if len(arr) < window:
        return np.array([], dtype=np.float64)
    csum = np.cumsum(np.insert(arr, 0, 0.0))
    return (csum[window:] - csum[:-window]) / window


def first_threshold_step(rolling_success_rate, cumulative_steps, window, threshold):
    """
    rolling_success_rate[i] 对应原序列中窗口 [i, i+window-1]
    因此窗口末尾回合对应的 cumulative_steps 索引为 i + window - 1
    """
    for i, v in enumerate(rolling_success_rate):
        if v >= threshold:
            end_idx = i + window - 1
            return float(cumulative_steps[end_idx])
    return float("nan")


def compute_seed_success_metrics(csv_path, window=100):
    (
        cumulative_steps,
        rewards,
        lengths,
        successes,
        position_errors,
        orientation_errors,
    ) = read_episode_rewards(csv_path)

    if len(successes) == 0:
        raise ValueError(f"{csv_path} 中没有有效 episode 数据。")

    overall_success_rate = float(np.mean(successes))
    overall_position_error = float(np.mean(position_errors))
    overall_orientation_error = float(np.mean(orientation_errors))

    rolling_success = rolling_mean(successes, window)
    rolling_pos_err = rolling_mean(position_errors, window)
    rolling_ori_err = rolling_mean(orientation_errors, window)

    final_rolling_success = float(rolling_success[-1]) if len(rolling_success) > 0 else float("nan")
    final_rolling_pos_err = float(rolling_pos_err[-1]) if len(rolling_pos_err) > 0 else float("nan")
    final_rolling_ori_err = float(rolling_ori_err[-1]) if len(rolling_ori_err) > 0 else float("nan")

    step_reach_80 = first_threshold_step(rolling_success, cumulative_steps, window, 0.80)
    step_reach_90 = first_threshold_step(rolling_success, cumulative_steps, window, 0.90)
    step_reach_95 = first_threshold_step(rolling_success, cumulative_steps, window, 0.95)

    return {
        "num_episodes": int(len(successes)),
        "overall_success_rate": overall_success_rate,
        "overall_position_error": overall_position_error,
        "overall_orientation_error": overall_orientation_error,
        f"final_rolling{window}_success_rate": final_rolling_success,
        f"final_rolling{window}_position_error": final_rolling_pos_err,
        f"final_rolling{window}_orientation_error": final_rolling_ori_err,
        "step_reach_sr80": step_reach_80,
        "step_reach_sr90": step_reach_90,
        "step_reach_sr95": step_reach_95,
        "rolling_success": rolling_success,
        "rolling_pos_err": rolling_pos_err,
        "rolling_ori_err": rolling_ori_err,
        "cumulative_steps": cumulative_steps,
    }


def main():
    parser = argparse.ArgumentParser(description="汇总多个随机种子的实验结果。")
    parser.add_argument("--root", type=str, required=True,
                        help="某组超参数结果目录，例如 results/.../algo..._batch_size..._aug..._chain")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5],
                        help="要汇总的随机种子列表。")
    parser.add_argument("--metric", type=str, default="last10_mean",
                        choices=["last", "last10_mean", "last20_mean", "best"],
                        help="每个 seed 的 reward 统计指标。默认 last10_mean")
    parser.add_argument("--window", type=int, default=100,
                        help="滑动窗口大小，默认100。")
    args = parser.parse_args()

    seed_reward_metrics = []
    seed_success_rate_metrics = []
    seed_pos_error_metrics = []
    seed_ori_error_metrics = []
    seed_step80_metrics = []
    seed_step90_metrics = []
    seed_step95_metrics = []

    reward_rows = []
    rolling_rows = []

    for seed in args.seeds:
        csv_path = os.path.join(args.root, f"seed_{seed}", "episode_rewards.csv")
        if not os.path.exists(csv_path):
            print(f"[WARN] 缺少文件: {csv_path}")
            continue

        reward_metric_value = compute_seed_metric(csv_path, metric=args.metric)
        success_metrics = compute_seed_success_metrics(csv_path, window=args.window)

        seed_reward_metrics.append(reward_metric_value)
        seed_success_rate_metrics.append(success_metrics[f"final_rolling{args.window}_success_rate"])
        seed_pos_error_metrics.append(success_metrics[f"final_rolling{args.window}_position_error"])
        seed_ori_error_metrics.append(success_metrics[f"final_rolling{args.window}_orientation_error"])
        seed_step80_metrics.append(success_metrics["step_reach_sr80"])
        seed_step90_metrics.append(success_metrics["step_reach_sr90"])
        seed_step95_metrics.append(success_metrics["step_reach_sr95"])

        reward_rows.append((
            seed,
            reward_metric_value,
            success_metrics["num_episodes"],
            success_metrics["overall_success_rate"],
            success_metrics["overall_position_error"],
            success_metrics["overall_orientation_error"],
            success_metrics[f"final_rolling{args.window}_success_rate"],
            success_metrics[f"final_rolling{args.window}_position_error"],
            success_metrics[f"final_rolling{args.window}_orientation_error"],
            success_metrics["step_reach_sr80"],
            success_metrics["step_reach_sr90"],
            success_metrics["step_reach_sr95"],
        ))

        rolling_success = success_metrics["rolling_success"]
        rolling_pos_err = success_metrics["rolling_pos_err"]
        rolling_ori_err = success_metrics["rolling_ori_err"]
        cumulative_steps = success_metrics["cumulative_steps"]

        for i in range(len(rolling_success)):
            end_episode_idx = i + args.window - 1
            rolling_rows.append((
                seed,
                i,
                end_episode_idx + 1,
                cumulative_steps[end_episode_idx],
                rolling_success[i],
                rolling_pos_err[i],
                rolling_ori_err[i],
            ))

    if len(seed_reward_metrics) == 0:
        raise RuntimeError("没有找到任何可用的 seed 结果。")

    reward_mean, reward_std, reward_ci_low, reward_ci_high = confidence_interval_95(seed_reward_metrics)
    success_mean, success_std, success_ci_low, success_ci_high = confidence_interval_95(seed_success_rate_metrics)
    pos_mean, pos_std, pos_ci_low, pos_ci_high = confidence_interval_95(seed_pos_error_metrics)
    ori_mean, ori_std, ori_ci_low, ori_ci_high = confidence_interval_95(seed_ori_error_metrics)

    step80_mean, step80_std, step80_ci_low, step80_ci_high = confidence_interval_95(seed_step80_metrics)
    step90_mean, step90_std, step90_ci_low, step90_ci_high = confidence_interval_95(seed_step90_metrics)
    step95_mean, step95_std, step95_ci_low, step95_ci_high = confidence_interval_95(seed_step95_metrics)

    summary_csv = os.path.join(args.root, "seed_summary.csv")
    with open(summary_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "seed",
            args.metric,
            "num_episodes",
            "overall_success_rate",
            "overall_position_error",
            "overall_orientation_error",
            f"final_rolling{args.window}_success_rate",
            f"final_rolling{args.window}_position_error",
            f"final_rolling{args.window}_orientation_error",
            "step_reach_sr80",
            "step_reach_sr90",
            "step_reach_sr95",
        ])
        for row in reward_rows:
            writer.writerow(row)

        writer.writerow([])
        writer.writerow([f"{args.metric}_mean", reward_mean])
        writer.writerow([f"{args.metric}_std", reward_std])
        writer.writerow([f"{args.metric}_ci95_low", reward_ci_low])
        writer.writerow([f"{args.metric}_ci95_high", reward_ci_high])

        writer.writerow([])
        writer.writerow([f"final_rolling{args.window}_success_rate_mean", success_mean])
        writer.writerow([f"final_rolling{args.window}_success_rate_std", success_std])
        writer.writerow([f"final_rolling{args.window}_success_rate_ci95_low", success_ci_low])
        writer.writerow([f"final_rolling{args.window}_success_rate_ci95_high", success_ci_high])

        writer.writerow([])
        writer.writerow([f"final_rolling{args.window}_position_error_mean", pos_mean])
        writer.writerow([f"final_rolling{args.window}_position_error_std", pos_std])
        writer.writerow([f"final_rolling{args.window}_position_error_ci95_low", pos_ci_low])
        writer.writerow([f"final_rolling{args.window}_position_error_ci95_high", pos_ci_high])

        writer.writerow([])
        writer.writerow([f"final_rolling{args.window}_orientation_error_mean", ori_mean])
        writer.writerow([f"final_rolling{args.window}_orientation_error_std", ori_std])
        writer.writerow([f"final_rolling{args.window}_orientation_error_ci95_low", ori_ci_low])
        writer.writerow([f"final_rolling{args.window}_orientation_error_ci95_high", ori_ci_high])

        writer.writerow([])
        writer.writerow(["step_reach_sr80_mean", step80_mean])
        writer.writerow(["step_reach_sr80_std", step80_std])
        writer.writerow(["step_reach_sr80_ci95_low", step80_ci_low])
        writer.writerow(["step_reach_sr80_ci95_high", step80_ci_high])

        writer.writerow([])
        writer.writerow(["step_reach_sr90_mean", step90_mean])
        writer.writerow(["step_reach_sr90_std", step90_std])
        writer.writerow(["step_reach_sr90_ci95_low", step90_ci_low])
        writer.writerow(["step_reach_sr90_ci95_high", step90_ci_high])

        writer.writerow([])
        writer.writerow(["step_reach_sr95_mean", step95_mean])
        writer.writerow(["step_reach_sr95_std", step95_std])
        writer.writerow(["step_reach_sr95_ci95_low", step95_ci_low])
        writer.writerow(["step_reach_sr95_ci95_high", step95_ci_high])

    rolling_csv = os.path.join(args.root, f"rolling{args.window}_summary_per_seed.csv")
    with open(rolling_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "seed",
            "window_index",
            "window_end_episode",
            "window_end_cumulative_steps",
            f"rolling{args.window}_success_rate",
            f"rolling{args.window}_position_error",
            f"rolling{args.window}_orientation_error",
        ])
        for row in rolling_rows:
            writer.writerow(row)

    summary_txt = os.path.join(args.root, "seed_summary.txt")
    with open(summary_txt, "w", encoding="utf-8") as f:
        f.write(f"reward_metric: {args.metric}\n")
        f.write(f"window: {args.window}\n")
        f.write(f"seeds: {args.seeds}\n")
        f.write(f"n: {len(seed_reward_metrics)}\n\n")

        f.write(f"{args.metric} mean: {reward_mean:.6f}\n")
        f.write(f"{args.metric} std: {reward_std:.6f}\n")
        f.write(f"{args.metric} 95% CI: [{reward_ci_low:.6f}, {reward_ci_high:.6f}]\n\n")

        f.write(f"final rolling-{args.window} success rate mean: {success_mean:.6f}\n")
        f.write(f"final rolling-{args.window} success rate std: {success_std:.6f}\n")
        f.write(f"final rolling-{args.window} success rate 95% CI: [{success_ci_low:.6f}, {success_ci_high:.6f}]\n\n")

        f.write(f"final rolling-{args.window} position error mean: {pos_mean:.6f}\n")
        f.write(f"final rolling-{args.window} position error std: {pos_std:.6f}\n")
        f.write(f"final rolling-{args.window} position error 95% CI: [{pos_ci_low:.6f}, {pos_ci_high:.6f}]\n\n")

        f.write(f"final rolling-{args.window} orientation error mean: {ori_mean:.6f}\n")
        f.write(f"final rolling-{args.window} orientation error std: {ori_std:.6f}\n")
        f.write(f"final rolling-{args.window} orientation error 95% CI: [{ori_ci_low:.6f}, {ori_ci_high:.6f}]\n\n")

        f.write(f"step_reach_sr80 mean: {step80_mean:.6f}\n")
        f.write(f"step_reach_sr80 std: {step80_std:.6f}\n")
        f.write(f"step_reach_sr80 95% CI: [{step80_ci_low:.6f}, {step80_ci_high:.6f}]\n\n")

        f.write(f"step_reach_sr90 mean: {step90_mean:.6f}\n")
        f.write(f"step_reach_sr90 std: {step90_std:.6f}\n")
        f.write(f"step_reach_sr90 95% CI: [{step90_ci_low:.6f}, {step90_ci_high:.6f}]\n\n")

        f.write(f"step_reach_sr95 mean: {step95_mean:.6f}\n")
        f.write(f"step_reach_sr95 std: {step95_std:.6f}\n")
        f.write(f"step_reach_sr95 95% CI: [{step95_ci_low:.6f}, {step95_ci_high:.6f}]\n")

    print("\n===== 多随机种子汇总结果 =====")
    print(f"reward metric                         : {args.metric}")
    print(f"window                                : {args.window}")
    print(f"n                                     : {len(seed_reward_metrics)}")
    print(f"{args.metric} mean                    : {reward_mean:.6f}")
    print(f"final rolling-{args.window} success   : {success_mean:.6f}")
    print(f"final rolling-{args.window} pos err   : {pos_mean:.6f}")
    print(f"final rolling-{args.window} ori err   : {ori_mean:.6f}")
    print(f"reach 80% step mean                   : {step80_mean}")
    print(f"reach 90% step mean                   : {step90_mean}")
    print(f"reach 95% step mean                   : {step95_mean}")
    print(f"已保存到: {summary_csv}")
    print(f"已保存到: {rolling_csv}")
    print(f"已保存到: {summary_txt}")


if __name__ == "__main__":
    main()










# import os
# import csv
# import math
# import argparse
# import numpy as np
#
#
# def read_episode_rewards(csv_path):
#     rewards = []
#     steps = []
#     lengths = []
#     successes = []
#     position_errors = []
#     orientation_errors = []
#
#     with open(csv_path, "r", newline="") as f:
#         reader = csv.DictReader(f)
#         for row in reader:
#             steps.append(float(row["cumulative_steps"]))
#             rewards.append(float(row["reward"]))
#             lengths.append(float(row["episode_length"]))
#
#             # 兼容旧文件：如果没有这些列就给默认值
#             successes.append(float(row["success"]) if "success" in row else 0.0)
#             position_errors.append(float(row["position_error"]) if "position_error" in row else float("inf"))
#             orientation_errors.append(float(row["orientation_error"]) if "orientation_error" in row else float("inf"))
#
#     return (
#         np.array(steps, dtype=np.float64),
#         np.array(rewards, dtype=np.float64),
#         np.array(lengths, dtype=np.float64),
#         np.array(successes, dtype=np.float64),
#         np.array(position_errors, dtype=np.float64),
#         np.array(orientation_errors, dtype=np.float64),
#     )
#
#
# def compute_seed_metric(csv_path, metric="last10_mean"):
#     steps, rewards, lengths, successes, position_errors, orientation_errors = read_episode_rewards(csv_path)
#
#     if len(rewards) == 0:
#         raise ValueError(f"{csv_path} 中没有有效 episode 数据。")
#
#     if metric == "last":
#         return float(rewards[-1])
#     elif metric == "last10_mean":
#         k = min(10, len(rewards))
#         return float(np.mean(rewards[-k:]))
#     elif metric == "last20_mean":
#         k = min(20, len(rewards))
#         return float(np.mean(rewards[-k:]))
#     elif metric == "best":
#         return float(np.max(rewards))
#     else:
#         raise ValueError(f"未知 metric: {metric}")
#
#
# def confidence_interval_95(values):
#     values = np.array(values, dtype=np.float64)
#     values = values[np.isfinite(values)]
#     n = len(values)
#
#     if n == 0:
#         return float("nan"), float("nan"), float("nan"), float("nan")
#
#     mean = np.mean(values)
#     std = np.std(values, ddof=1) if n > 1 else 0.0
#     se = std / math.sqrt(n) if n > 0 else 0.0
#
#     t_critical = 2.776 if n == 5 else 1.96
#     ci_half = t_critical * se
#     return mean, std, mean - ci_half, mean + ci_half
#
#
# def rolling_mean(arr, window):
#     arr = np.asarray(arr, dtype=np.float64)
#     if len(arr) < window:
#         return np.array([], dtype=np.float64)
#     csum = np.cumsum(np.insert(arr, 0, 0.0))
#     return (csum[window:] - csum[:-window]) / window
#
#
# def first_threshold_step(rolling_success_rate, cumulative_steps, window, threshold):
#     """
#     rolling_success_rate[i] 对应原序列中窗口 [i, i+window-1]
#     因此窗口末尾回合对应的 cumulative_steps 索引为 i + window - 1
#     """
#     for i, v in enumerate(rolling_success_rate):
#         if v >= threshold:
#             end_idx = i + window - 1
#             return float(cumulative_steps[end_idx])
#     return float("nan")
#
#
# def compute_seed_success_metrics(csv_path, window=100):
#     (
#         cumulative_steps,
#         rewards,
#         lengths,
#         successes,
#         position_errors,
#         orientation_errors,
#     ) = read_episode_rewards(csv_path)
#
#     if len(successes) == 0:
#         raise ValueError(f"{csv_path} 中没有有效 episode 数据。")
#
#     overall_success_rate = float(np.mean(successes))
#     overall_position_error = float(np.mean(position_errors))
#     overall_orientation_error = float(np.mean(orientation_errors))
#
#     rolling_success = rolling_mean(successes, window)
#     rolling_pos_err = rolling_mean(position_errors, window)
#     rolling_ori_err = rolling_mean(orientation_errors, window)
#
#     final_rolling_success = float(rolling_success[-1]) if len(rolling_success) > 0 else float("nan")
#     final_rolling_pos_err = float(rolling_pos_err[-1]) if len(rolling_pos_err) > 0 else float("nan")
#     final_rolling_ori_err = float(rolling_ori_err[-1]) if len(rolling_ori_err) > 0 else float("nan")
#
#     step_reach_80 = first_threshold_step(rolling_success, cumulative_steps, window, 0.80)
#     step_reach_90 = first_threshold_step(rolling_success, cumulative_steps, window, 0.90)
#     step_reach_95 = first_threshold_step(rolling_success, cumulative_steps, window, 0.95)
#
#     return {
#         "num_episodes": int(len(successes)),
#         "overall_success_rate": overall_success_rate,
#         "overall_position_error": overall_position_error,
#         "overall_orientation_error": overall_orientation_error,
#         "final_rolling100_success_rate": final_rolling_success,
#         "final_rolling100_position_error": final_rolling_pos_err,
#         "final_rolling100_orientation_error": final_rolling_ori_err,
#         "step_reach_sr80": step_reach_80,
#         "step_reach_sr90": step_reach_90,
#         "step_reach_sr95": step_reach_95,
#         "rolling_success": rolling_success,
#         "rolling_pos_err": rolling_pos_err,
#         "rolling_ori_err": rolling_ori_err,
#         "cumulative_steps": cumulative_steps,
#     }
#
#
# def main():
#     parser = argparse.ArgumentParser(description="汇总多个随机种子的实验结果。")
#     parser.add_argument("--root", type=str, required=True,
#                         help="某组超参数结果目录，例如 results/.../lr0.0006_batch_size512_aug2_chain")
#     parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
#                         help="要汇总的随机种子列表。")
#     parser.add_argument("--metric", type=str, default="last10_mean",
#                         choices=["last", "last10_mean", "last20_mean", "best"],
#                         help="每个 seed 的 reward 统计指标。默认 last10_mean")
#     parser.add_argument("--window", type=int, default=100,
#                         help="滑动窗口大小，默认100。")
#     args = parser.parse_args()
#
#     seed_reward_metrics = []
#     seed_success_rate_metrics = []
#     seed_pos_error_metrics = []
#     seed_ori_error_metrics = []
#     seed_step80_metrics = []
#     seed_step90_metrics = []
#     seed_step95_metrics = []
#
#     reward_rows = []
#     rolling_rows = []
#
#     for seed in args.seeds:
#         csv_path = os.path.join(args.root, f"seed_{seed}", "episode_rewards.csv")
#         if not os.path.exists(csv_path):
#             print(f"[WARN] 缺少文件: {csv_path}")
#             continue
#
#         reward_metric_value = compute_seed_metric(csv_path, metric=args.metric)
#         success_metrics = compute_seed_success_metrics(csv_path, window=args.window)
#
#         seed_reward_metrics.append(reward_metric_value)
#         seed_success_rate_metrics.append(success_metrics["final_rolling100_success_rate"])
#         seed_pos_error_metrics.append(success_metrics["final_rolling100_position_error"])
#         seed_ori_error_metrics.append(success_metrics["final_rolling100_orientation_error"])
#         seed_step80_metrics.append(success_metrics["step_reach_sr80"])
#         seed_step90_metrics.append(success_metrics["step_reach_sr90"])
#         seed_step95_metrics.append(success_metrics["step_reach_sr95"])
#
#         reward_rows.append((
#             seed,
#             reward_metric_value,
#             success_metrics["num_episodes"],
#             success_metrics["overall_success_rate"],
#             success_metrics["overall_position_error"],
#             success_metrics["overall_orientation_error"],
#             success_metrics["final_rolling100_success_rate"],
#             success_metrics["final_rolling100_position_error"],
#             success_metrics["final_rolling100_orientation_error"],
#             success_metrics["step_reach_sr80"],
#             success_metrics["step_reach_sr90"],
#             success_metrics["step_reach_sr95"],
#         ))
#
#         rolling_success = success_metrics["rolling_success"]
#         rolling_pos_err = success_metrics["rolling_pos_err"]
#         rolling_ori_err = success_metrics["rolling_ori_err"]
#         cumulative_steps = success_metrics["cumulative_steps"]
#
#         for i in range(len(rolling_success)):
#             end_episode_idx = i + args.window - 1
#             rolling_rows.append((
#                 seed,
#                 i,
#                 end_episode_idx + 1,  # 习惯上输出为第几个episode，1-based
#                 cumulative_steps[end_episode_idx],
#                 rolling_success[i],
#                 rolling_pos_err[i],
#                 rolling_ori_err[i],
#             ))
#
#     if len(seed_reward_metrics) == 0:
#         raise RuntimeError("没有找到任何可用的 seed 结果。")
#
#     reward_mean, reward_std, reward_ci_low, reward_ci_high = confidence_interval_95(seed_reward_metrics)
#     success_mean, success_std, success_ci_low, success_ci_high = confidence_interval_95(seed_success_rate_metrics)
#     pos_mean, pos_std, pos_ci_low, pos_ci_high = confidence_interval_95(seed_pos_error_metrics)
#     ori_mean, ori_std, ori_ci_low, ori_ci_high = confidence_interval_95(seed_ori_error_metrics)
#
#     step80_mean, step80_std, step80_ci_low, step80_ci_high = confidence_interval_95(seed_step80_metrics)
#     step90_mean, step90_std, step90_ci_low, step90_ci_high = confidence_interval_95(seed_step90_metrics)
#     step95_mean, step95_std, step95_ci_low, step95_ci_high = confidence_interval_95(seed_step95_metrics)
#
#     summary_csv = os.path.join(args.root, "seed_summary.csv")
#     with open(summary_csv, "w", newline="") as f:
#         writer = csv.writer(f)
#         writer.writerow([
#             "seed",
#             args.metric,
#             "num_episodes",
#             "overall_success_rate",
#             "overall_position_error",
#             "overall_orientation_error",
#             f"final_rolling{args.window}_success_rate",
#             f"final_rolling{args.window}_position_error",
#             f"final_rolling{args.window}_orientation_error",
#             "step_reach_sr80",
#             "step_reach_sr90",
#             "step_reach_sr95",
#         ])
#         for row in reward_rows:
#             writer.writerow(row)
#
#         writer.writerow([])
#         writer.writerow([f"{args.metric}_mean", reward_mean])
#         writer.writerow([f"{args.metric}_std", reward_std])
#         writer.writerow([f"{args.metric}_ci95_low", reward_ci_low])
#         writer.writerow([f"{args.metric}_ci95_high", reward_ci_high])
#
#         writer.writerow([])
#         writer.writerow([f"final_rolling{args.window}_success_rate_mean", success_mean])
#         writer.writerow([f"final_rolling{args.window}_success_rate_std", success_std])
#         writer.writerow([f"final_rolling{args.window}_success_rate_ci95_low", success_ci_low])
#         writer.writerow([f"final_rolling{args.window}_success_rate_ci95_high", success_ci_high])
#
#         writer.writerow([])
#         writer.writerow([f"final_rolling{args.window}_position_error_mean", pos_mean])
#         writer.writerow([f"final_rolling{args.window}_position_error_std", pos_std])
#         writer.writerow([f"final_rolling{args.window}_position_error_ci95_low", pos_ci_low])
#         writer.writerow([f"final_rolling{args.window}_position_error_ci95_high", pos_ci_high])
#
#         writer.writerow([])
#         writer.writerow([f"final_rolling{args.window}_orientation_error_mean", ori_mean])
#         writer.writerow([f"final_rolling{args.window}_orientation_error_std", ori_std])
#         writer.writerow([f"final_rolling{args.window}_orientation_error_ci95_low", ori_ci_low])
#         writer.writerow([f"final_rolling{args.window}_orientation_error_ci95_high", ori_ci_high])
#
#         writer.writerow([])
#         writer.writerow(["step_reach_sr80_mean", step80_mean])
#         writer.writerow(["step_reach_sr80_std", step80_std])
#         writer.writerow(["step_reach_sr80_ci95_low", step80_ci_low])
#         writer.writerow(["step_reach_sr80_ci95_high", step80_ci_high])
#
#         writer.writerow([])
#         writer.writerow(["step_reach_sr90_mean", step90_mean])
#         writer.writerow(["step_reach_sr90_std", step90_std])
#         writer.writerow(["step_reach_sr90_ci95_low", step90_ci_low])
#         writer.writerow(["step_reach_sr90_ci95_high", step90_ci_high])
#
#         writer.writerow([])
#         writer.writerow(["step_reach_sr95_mean", step95_mean])
#         writer.writerow(["step_reach_sr95_std", step95_std])
#         writer.writerow(["step_reach_sr95_ci95_low", step95_ci_low])
#         writer.writerow(["step_reach_sr95_ci95_high", step95_ci_high])
#
#     rolling_csv = os.path.join(args.root, "rolling100_summary_per_seed.csv")
#     with open(rolling_csv, "w", newline="") as f:
#         writer = csv.writer(f)
#         writer.writerow([
#             "seed",
#             "window_index",
#             "window_end_episode",
#             "window_end_cumulative_steps",
#             f"rolling{args.window}_success_rate",
#             f"rolling{args.window}_position_error",
#             f"rolling{args.window}_orientation_error",
#         ])
#         for row in rolling_rows:
#             writer.writerow(row)
#
#     summary_txt = os.path.join(args.root, "seed_summary.txt")
#     with open(summary_txt, "w", encoding="utf-8") as f:
#         f.write(f"reward_metric: {args.metric}\n")
#         f.write(f"window: {args.window}\n")
#         f.write(f"seeds: {args.seeds}\n")
#         f.write(f"n: {len(seed_reward_metrics)}\n\n")
#
#         f.write(f"{args.metric} mean: {reward_mean:.6f}\n")
#         f.write(f"{args.metric} std: {reward_std:.6f}\n")
#         f.write(f"{args.metric} 95% CI: [{reward_ci_low:.6f}, {reward_ci_high:.6f}]\n\n")
#
#         f.write(f"final rolling-{args.window} success rate mean: {success_mean:.6f}\n")
#         f.write(f"final rolling-{args.window} success rate std: {success_std:.6f}\n")
#         f.write(f"final rolling-{args.window} success rate 95% CI: [{success_ci_low:.6f}, {success_ci_high:.6f}]\n\n")
#
#         f.write(f"final rolling-{args.window} position error mean: {pos_mean:.6f}\n")
#         f.write(f"final rolling-{args.window} position error std: {pos_std:.6f}\n")
#         f.write(f"final rolling-{args.window} position error 95% CI: [{pos_ci_low:.6f}, {pos_ci_high:.6f}]\n\n")
#
#         f.write(f"final rolling-{args.window} orientation error mean: {ori_mean:.6f}\n")
#         f.write(f"final rolling-{args.window} orientation error std: {ori_std:.6f}\n")
#         f.write(f"final rolling-{args.window} orientation error 95% CI: [{ori_ci_low:.6f}, {ori_ci_high:.6f}]\n\n")
#
#         f.write(f"step_reach_sr80 mean: {step80_mean:.6f}\n")
#         f.write(f"step_reach_sr80 std: {step80_std:.6f}\n")
#         f.write(f"step_reach_sr80 95% CI: [{step80_ci_low:.6f}, {step80_ci_high:.6f}]\n\n")
#
#         f.write(f"step_reach_sr90 mean: {step90_mean:.6f}\n")
#         f.write(f"step_reach_sr90 std: {step90_std:.6f}\n")
#         f.write(f"step_reach_sr90 95% CI: [{step90_ci_low:.6f}, {step90_ci_high:.6f}]\n\n")
#
#         f.write(f"step_reach_sr95 mean: {step95_mean:.6f}\n")
#         f.write(f"step_reach_sr95 std: {step95_std:.6f}\n")
#         f.write(f"step_reach_sr95 95% CI: [{step95_ci_low:.6f}, {step95_ci_high:.6f}]\n")
#
#     print("\n===== 多随机种子汇总结果 =====")
#     print(f"reward metric                         : {args.metric}")
#     print(f"window                                : {args.window}")
#     print(f"n                                     : {len(seed_reward_metrics)}")
#     print(f"{args.metric} mean                    : {reward_mean:.6f}")
#     print(f"final rolling-{args.window} success   : {success_mean:.6f}")
#     print(f"final rolling-{args.window} pos err   : {pos_mean:.6f}")
#     print(f"final rolling-{args.window} ori err   : {ori_mean:.6f}")
#     print(f"reach 80% step mean                   : {step80_mean}")
#     print(f"reach 90% step mean                   : {step90_mean}")
#     print(f"reach 95% step mean                   : {step95_mean}")
#     print(f"已保存到: {summary_csv}")
#     print(f"已保存到: {rolling_csv}")
#     print(f"已保存到: {summary_txt}")
#
#
# if __name__ == "__main__":
#     main()
#
#
#
#
#
#
#
