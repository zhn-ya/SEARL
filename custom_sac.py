from __future__ import annotations

import io
import inspect
import pathlib
from collections import deque
from typing import Type, Union

import numpy as np
import torch
import torch.nn.functional as F

from stable_baselines3 import SAC
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.save_util import load_from_zip_file
from stable_baselines3.common.type_aliases import GymEnv, Schedule
from stable_baselines3.common.utils import polyak_update


def cal_kl_div_diag_gaussians(mu1, std1, mu2, std2) -> torch.Tensor:
    eps = 1e-7
    kl = (
        torch.log((std2 + eps) / (std1 + eps))
        + (std1.pow(2) + (mu1 - mu2).pow(2)) / (2.0 * std2.pow(2) + eps)
        - 0.5
    )
    return kl.sum(dim=1, keepdim=True).mean()


class CustomSAC(SAC):
    def __init__(
        self,
        policy: Union[str, Type[BasePolicy]],
        env: Union[GymEnv, str],
        actor_lr,
        critic_lr,
        aug_ratio: int = 0,
        eda_obs_dim: int = 9,
        use_chain: bool = False,
        v_reg_coef: float = 0.05,
        p_reg_coef: float = 1e-4,
        history_len: int = 8,
        reg_his_idx: int = 2,
        **kwargs,
    ):
        super_kwargs = kwargs.copy()
        if "learning_rate" in super_kwargs:
            del super_kwargs["learning_rate"]

        self.actor_lr_schedule = actor_lr
        self.critic_lr_schedule = critic_lr

        self.aug_ratio = int(aug_ratio)
        self.eda_obs_dim = int(eda_obs_dim)
        self.use_chain = bool(use_chain)
        self.v_reg_coef = float(v_reg_coef)
        self.p_reg_coef = float(p_reg_coef)
        self.reg_his_idx = int(reg_his_idx)

        self.his_policy_list = deque(maxlen=history_len) if self.use_chain else None

        super().__init__(policy=policy, env=env, learning_rate=actor_lr, **super_kwargs)

    def _setup_model(self) -> None:
        super()._setup_model()

        self.actor.optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.learning_rate(1))
        self.critic.optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.critic_lr_schedule(1))

        if self.use_chain:
            self.his_policy_list.clear()

    def _update_learning_rate(self, optimizers):
        progress_remaining = float(self._current_progress_remaining)

        new_actor_lr = self.actor_lr_schedule(progress_remaining)
        for pg in optimizers[0].param_groups:
            pg["lr"] = float(new_actor_lr)

        new_critic_lr = self.critic_lr_schedule(progress_remaining)
        for pg in optimizers[1].param_groups:
            pg["lr"] = float(new_critic_lr)

    # --------------------------
    # Mirror EDA
    # --------------------------
    def _aug_probability_from_ratio(self) -> float:
        if self.aug_ratio == 0:
            return 0.0
        if self.aug_ratio == 1:
            return 1.0
        if self.aug_ratio == 2:
            return 0.5
        if self.aug_ratio == 3:
            return 0.75
        if self.aug_ratio == 4:
            return 0.25
        return 0.0

    def _mirror_obs(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Env first 9 dims:
        [vec_to_target_world(3), chassis_forward_vec(3), target_orientation_vec(3)]
        Mirror on y-axis => negate y-components [1, 4, 7]
        """
        obs_m = obs.clone()
        if obs_m.shape[1] >= 8:
            obs_m[:, 1] = -obs_m[:, 1]
            obs_m[:, 4] = -obs_m[:, 4]
            obs_m[:, 7] = -obs_m[:, 7]
        return obs_m

    def _mirror_action(self, actions: torch.Tensor) -> torch.Tensor:
        """
        Env action:
        [throttle, steer]
        Mirror => steer sign flip
        """
        act_m = actions.clone()
        if act_m.shape[1] >= 2:
            act_m[:, 1] = -act_m[:, 1]
        return act_m

    def _apply_mirror_eda(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor | None = None,
        next_obs: torch.Tensor | None = None,
    ):
        p = self._aug_probability_from_ratio()
        if p <= 0.0:
            return obs, actions, next_obs

        bz = obs.shape[0]
        mask = (torch.rand(bz, device=self.device) < p).view(-1, 1)

        obs_aug = obs.clone()
        obs_m = self._mirror_obs(obs)
        obs_aug = torch.where(mask, obs_m, obs_aug)

        actions_aug = None
        if actions is not None:
            actions_aug = actions.clone()
            act_m = self._mirror_action(actions)
            actions_aug = torch.where(mask, act_m, actions_aug)

        next_obs_aug = None
        if next_obs is not None:
            next_obs_aug = next_obs.clone()
            next_obs_m = self._mirror_obs(next_obs)
            next_obs_aug = torch.where(mask, next_obs_m, next_obs_aug)

        return obs_aug, actions_aug, next_obs_aug

    # --------------------------
    # Snapshot helpers
    # --------------------------
    def _snapshot_policy(self):
        policy_class = self.policy.__class__
        policy_copy = policy_class(
            observation_space=self.observation_space,
            action_space=self.action_space,
            lr_schedule=self.learning_rate,
            **self.policy_kwargs,
        ).to(self.device)

        policy_copy.load_state_dict(self.policy.state_dict())
        policy_copy.eval()
        for p in policy_copy.parameters():
            p.requires_grad = False
        return policy_copy

    def _critic_mean_q(self, critic_module, obs, actions):
        q_values = critic_module(obs, actions)
        if isinstance(q_values, (list, tuple)):
            q_values = torch.cat(q_values, dim=1)
        if q_values.dim() == 1:
            q_values = q_values.unsqueeze(1)
        return q_values.mean(dim=1, keepdim=True)

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate([self.actor.optimizer, self.critic.optimizer])

        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses = [], []
        v_reg_losses, p_reg_losses = [], []

        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)

            aug_obs, aug_actions, aug_next_obs = self._apply_mirror_eda(
                replay_data.observations,
                replay_data.actions,
                replay_data.next_observations,
            )

            if self.use_sde:
                self.actor.reset_noise()

            actions_pi, log_prob = self.actor.action_log_prob(aug_obs)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = torch.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor

            ent_coefs.append(ent_coef.item())

            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with torch.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(aug_next_obs)

                next_q_values = self.critic_target(aug_next_obs, next_actions)
                if isinstance(next_q_values, (list, tuple)):
                    next_q_values = torch.cat(next_q_values, dim=1)

                next_q_values, _ = torch.min(next_q_values, dim=1, keepdim=True)
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)

                target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values

            current_q_values = self.critic(aug_obs, aug_actions)
            if not isinstance(current_q_values, (list, tuple)):
                current_q_values = [current_q_values]

            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)

            v_reg_loss = torch.tensor(0.0, device=self.device)
            p_reg_loss = torch.tensor(0.0, device=self.device)

            if self.use_chain and self.his_policy_list is not None and len(self.his_policy_list) >= self.reg_his_idx:
                his_policy = self.his_policy_list[-self.reg_his_idx]
                reg_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
                reg_obs, reg_actions, _ = self._apply_mirror_eda(reg_data.observations, reg_data.actions, None)

                with torch.no_grad():
                    his_q_mean = self._critic_mean_q(his_policy.critic, reg_obs, reg_actions)
                cur_q_mean = self._critic_mean_q(self.critic, reg_obs, reg_actions)

                v_reg_loss = F.mse_loss(cur_q_mean, his_q_mean)
                critic_loss = critic_loss + self.v_reg_coef * v_reg_loss

            critic_losses.append(critic_loss.item())
            v_reg_losses.append(v_reg_loss.item())

            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
            self.critic.optimizer.step()

            # SAC: actor 每个 gradient step 都更新
            q_values_pi = self.critic(aug_obs, actions_pi)
            if isinstance(q_values_pi, (list, tuple)):
                q_values_pi = torch.cat(q_values_pi, dim=1)
            min_qf_pi, _ = torch.min(q_values_pi, dim=1, keepdim=True)

            actor_loss = (ent_coef * log_prob - min_qf_pi).mean()

            if self.use_chain and self.his_policy_list is not None and len(self.his_policy_list) >= self.reg_his_idx:
                his_policy = self.his_policy_list[-self.reg_his_idx]

                reg_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
                reg_obs, _, _ = self._apply_mirror_eda(reg_data.observations, None, None)

                if self.policy.features_extractor is not None:
                    reg_features = self.policy.features_extractor(reg_obs)
                else:
                    reg_features = reg_obs

                latent_pi = self.actor.latent_pi(reg_features)
                mu = self.actor.mu(latent_pi)
                log_std = self.actor.log_std(latent_pi)
                log_std = torch.clamp(log_std, -20, 2)
                std = torch.exp(log_std)

                with torch.no_grad():
                    if his_policy.features_extractor is not None:
                        his_reg_features = his_policy.features_extractor(reg_obs)
                    else:
                        his_reg_features = reg_obs

                    his_latent_pi = his_policy.actor.latent_pi(his_reg_features)
                    his_mu = his_policy.actor.mu(his_latent_pi)
                    his_log_std = his_policy.actor.log_std(his_latent_pi)
                    his_log_std = torch.clamp(his_log_std, -20, 2)
                    his_std = torch.exp(his_log_std)

                p_reg_loss = cal_kl_div_diag_gaussians(mu, std, his_mu, his_std)
                actor_loss = actor_loss + self.p_reg_coef * p_reg_loss

            actor_losses.append(actor_loss.item())
            p_reg_losses.append(p_reg_loss.item())

            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
            self.actor.optimizer.step()

            with torch.no_grad():
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)

            if self.use_chain:
                self.his_policy_list.append(self._snapshot_policy())

        self._n_updates += gradient_steps

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        if len(ent_coef_losses) > 0:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        if len(actor_losses) > 0:
            self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        if self.use_chain:
            self.logger.record("train/v_reg_loss", np.mean(v_reg_losses))
            if len(p_reg_losses) > 0:
                self.logger.record("train/p_reg_loss", np.mean(p_reg_losses))

    def learn(self, *args, **kwargs):
        if self.use_chain and self.his_policy_list is not None and len(self.his_policy_list) == 0:
            if self.policy is None:
                self._setup_model()
            self.his_policy_list.append(self._snapshot_policy())
        return super().learn(*args, **kwargs)

    @classmethod
    def load(
        cls,
        path: Union[str, pathlib.Path, io.BufferedIOBase],
        env=None,
        device: str = "auto",
        **kwargs,
    ):
        data, params, pytorch_variables = load_from_zip_file(path, device=device)

        if "policy_kwargs" not in data:
            data["policy_kwargs"] = {}

        init_args = inspect.signature(cls.__init__).parameters.keys()
        init_kwargs = {k: v for k, v in data.items() if k in init_args}

        init_kwargs["env"] = env
        init_kwargs["device"] = device
        init_kwargs["_init_setup_model"] = False
        init_kwargs["actor_lr"] = kwargs.get("actor_lr", lambda _: 0.0)
        init_kwargs["critic_lr"] = kwargs.get("critic_lr", lambda _: 0.0)

        model = cls(policy=data["policy_class"], **init_kwargs)
        model.__dict__.update(data)
        model._setup_model()
        model.set_parameters(params, exact_match=True, device=device)
        model.policy.eval()

        print(f"\033[92m[INFO] CustomSAC model loaded successfully from {path}\033[0m")
        return model