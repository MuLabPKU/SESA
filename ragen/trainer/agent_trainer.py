"""
FSDP PPO Trainer with Ray-based single controller.
Adapted from the excellently written verl implementation.
"""

import json
import os
import uuid
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pprint import pprint
from typing import Dict, Optional, Type, Any, List

import numpy as np
import ray
import torch
from codetiming import Timer
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from ragen.trainer import core_algos
from ragen.trainer.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
    reduce_metrics,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger
from verl.workers.rollout.async_server import AsyncLLMServerManager

WorkerType = Type[Worker]


from verl.trainer.ppo.ray_trainer import Role, ResourcePoolManager, compute_response_mask, _timer, apply_kl_penalty, AdvantageEstimator
from verl.trainer.ppo.ray_trainer import RayPPOTrainer as VerlRayPPOTrainer

import torch
from verl.utils.torch_functional import masked_mean

from ragen.llm_agent.agent_proxy import LLMAgentProxy
from ragen.utils import GenerationsLogger


def compute_advantage(data: DataProto, adv_estimator, gamma=1.0, lam=1.0, num_repeat=1, multi_turn=False, norm_adv_by_std_in_grpo=True, bi_level_gae=False, high_level_gamma=1.0):
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch:
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    # TODO: add other ways to estimate advantages
    if adv_estimator == AdvantageEstimator.GAE:
        if bi_level_gae:
            advantages, returns = core_algos.compute_bi_level_gae_advantage_return(
                token_level_rewards=data.batch["token_level_rewards"],
                values=data.batch["values"],
                loss_mask=data.batch["response_mask"],
                gamma=gamma,
                lam=lam,
                high_level_gamma=high_level_gamma,
            )
        else:
            advantages, returns = core_algos.compute_gae_advantage_return(
                token_level_rewards=data.batch["token_level_rewards"],
                values=data.batch["values"],
                response_mask=data.batch["response_mask"],
                gamma=gamma,
                lam=lam,
            )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GRPO:
        # TODO: test on more adv estimator type
        grpo_calculation_mask = data.batch["response_mask"]
        if multi_turn:
            # If multi-turn, replace the mask with the relevant part of loss_mask
            response_length = grpo_calculation_mask.size(1)  # Get length from the initial response mask
            grpo_calculation_mask = data.batch["loss_mask"][:, -response_length:]  # This mask is the one intended for GRPO
        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE:
        advantages, returns = core_algos.compute_reinforce_plus_plus_baseline_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REMAX:
        advantages, returns = core_algos.compute_remax_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            reward_baselines=data.batch["reward_baselines"],
            response_mask=data.batch["response_mask"],
        )

        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.RLOO:
        advantages, returns = core_algos.compute_rloo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        raise NotImplementedError
    return data


class RayAgentTrainer(VerlRayPPOTrainer):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(self,
                 config,
                 tokenizer,
                 role_worker_mapping: dict[Role, WorkerType],
                 resource_pool_manager: ResourcePoolManager,
                 ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
                 processor=None,
                 reward_fn=None,
                 val_reward_fn=None):

        super().__init__(config, tokenizer, role_worker_mapping, resource_pool_manager, ray_worker_group_cls, processor, reward_fn, val_reward_fn)
        self.ref_in_actor = config.actor_rollout_ref.model.get('lora_rank', 0) > 0
        # do not use the original val logger, but use this here
        self.generations_logger = GenerationsLogger()

        
    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler):
        assert self.config.trainer.total_training_steps is not None, "must determine total training steps"
        total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")
        # val_start = 100000
        # self.train_seeds = [seed for seed in range(0, self.config.trainer.total_training_steps * 1000, 1000)]
        # self.val_seeds = [seed for seed in range(val_start, val_start + self.config.trainer.validation_steps)]

    def init_agent_proxy(self):
        self.agent_proxy = LLMAgentProxy(
            config=self.config,
            actor_rollout_wg=self.actor_rollout_wg,
            tokenizer=self.tokenizer
        )
    def _maybe_log_generations(self, inputs, outputs, scores, _type="val"):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.generations_to_log_to_wandb[_type]

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.generations_logger.log(self.config.trainer.logger, samples, self.global_steps, _type)

    def _validate(self):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_scores = []

        env_metric_dict = {}
        for step in range(self.config.trainer.validation_steps):
            meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
            }
            test_gen_batch = DataProto(batch=None, non_tensor_batch=None, meta_info=meta_info)
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # pad to be divisible by dp_size
            import time
            start_time = time.time()
            test_batch = self.agent_proxy.rollout(test_gen_batch, val=True)
            end_time = time.time()
            print(f"validation generation time: {end_time - start_time} seconds")
            for key, value in test_batch.meta_info["metrics"].items():
                if "val-env/" + key not in env_metric_dict:
                    env_metric_dict["val-env/" + key] = []
                env_metric_dict["val-env/" + key].append(value)

            # Store generated outputs
            output_ids = test_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            # evaluate using reward_function
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_extra_infos_dict["reward"].extend(scores)
            if "reward_extra_info" in result:
                for key, lst in result["reward_extra_info"].items():
                    reward_extra_infos_dict[key].extend(lst)

            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

            # Align sample_inputs length with generated outputs (handle serial branching)
            # Prefer env_ids as prompt keys; fallback to empty strings
            env_ids = test_batch.non_tensor_batch.get("env_ids", None)
            if env_ids is not None:
                try:
                    ids_list = env_ids.tolist()
                except Exception:
                    ids_list = list(env_ids)
                input_texts = [f"env:{eid}" for eid in ids_list]
            else:
                input_texts = [""] * reward_tensor.shape[0]
            sample_inputs.extend(input_texts)

        self._maybe_log_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores, _type="val")

        # dump generations
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                scores=sample_scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
            )

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        data_sources = np.concatenate(data_source_lst, axis=0)

        data_src2var2metric2val = process_validation_metrics(data_sources, sample_inputs, reward_extra_infos_dict)
        metric_dict = reduce_metrics(env_metric_dict)

        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (var_name == core_var) and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"]) and (f"@{n_max}" in metric_name):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        return metric_dict

    def init_workers(self):
        """Init resource pool and worker group"""
        self.resource_pool_manager.create_resource_pool()
 
        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=self.config.critic)
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy and not self.ref_in_actor:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RefPolicy], config=self.config.actor_rollout_ref, role="ref")
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        self.wg_dicts = []
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls, **wg_kwargs)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
            # keep the referece of WorkerDict to support ray >= 2.31. Ref: https://github.com/ray-project/ray/pull/45699
            self.wg_dicts.append(wg_dict)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        if self.use_rm:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

        # create async rollout manager and request scheduler
        self.async_rollout_mode = False
        if self.config.actor_rollout_ref.rollout.mode == "async":
            self.async_rollout_mode = True
            self.async_rollout_manager = AsyncLLMServerManager(
                config=self.config.actor_rollout_ref,
                worker_group=self.actor_rollout_wg,
            )


    def _save_checkpoint(self):
        """ 
        Different from VerlRayPPOTrainer, we have no dataloader so we won"t save it. Other logic is the same.
        """
        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print("Warning: remove_previous_ckpt_in_save is deprecated," + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead")
        max_actor_ckpt_to_keep = self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        max_critic_ckpt_to_keep = self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1

        self.actor_rollout_wg.save_checkpoint(actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep)

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, "critic")
            critic_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "critic")
            self.critic_wg.save_checkpoint(critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep)

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt")
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
         to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """

        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None

        def _process_batch_for_logging(batch, max_rows=16):
            """Prepare (input, output, score) for logging.
            - input: decode full prompt (conversation) from input_ids
            - output: take LAST assistant message content from non_tensor_batch['messages_list']
            - score: sum over last token scores (token_level_scores or rm_scores)
            """
            inputs = []
            outputs = []
            scores = []

            # Inputs: full conversation text
            prompts = batch.batch.get("prompts", batch.batch.get("input_ids"))
            if prompts is not None:
                try:
                    inputs = self.tokenizer.batch_decode(prompts, skip_special_tokens=True)
                except Exception:
                    inputs = []

            n = len(inputs)

            # Outputs: last assistant message from messages_list
            last_assistant = []
            try:
                ml = batch.non_tensor_batch.get("messages_list", None)
                if ml is not None:
                    if hasattr(ml, "tolist"):
                        ml = ml.tolist()
                    for msgs in ml[:n]:
                        la = ""
                        if isinstance(msgs, (list, tuple)):
                            for m in reversed(msgs):
                                if isinstance(m, dict) and m.get("role") == "assistant":
                                    la = m.get("content", "")
                                    break
                        last_assistant.append(la)
            except Exception:
                pass
            if len(last_assistant) != n:
                last_assistant = [""] * n
            outputs = last_assistant

            # Scores
            try:
                if "token_level_scores" in batch.batch:
                    scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                else:
                    scores = batch.batch["rm_scores"].sum(-1).cpu().tolist()
            except Exception:
                scores = [0.0] * n

            # Build selection indices that include branched samples
            total = len(inputs)
            indices = list(range(total))
            try:
                group_ids = batch.non_tensor_batch.get("group_ids", None)
                env_ids = batch.non_tensor_batch.get("env_ids", None)
                if group_ids is not None and env_ids is not None:
                    if hasattr(group_ids, "tolist"):
                        group_ids = group_ids.tolist()
                    if hasattr(env_ids, "tolist"):
                        env_ids = env_ids.tolist()

                    # Focus on the first group in the batch (typical ordering), and interleave by branches per env_id
                    if len(group_ids) > 0:
                        first_gid = group_ids[0]
                        first_group_indices = [i for i, g in enumerate(group_ids) if g == first_gid]

                        # Group indices by env_id to expose branches
                        env_to_idxs = {}
                        for i in first_group_indices:
                            env_to_idxs.setdefault(env_ids[i], []).append(i)

                        # Round-robin across branch depth so branches get included
                        ordered = []
                        max_branches = max((len(v) for v in env_to_idxs.values()), default=0)
                        env_keys = list(env_to_idxs.keys())
                        for b in range(max_branches):
                            for e in env_keys:
                                lst = env_to_idxs[e]
                                if b < len(lst):
                                    ordered.append(lst[b])
                                    if len(ordered) >= max_rows:
                                        break
                            if len(ordered) >= max_rows:
                                break

                        # If not enough, pad with remaining indices from other groups
                        if len(ordered) < max_rows:
                            rest = [i for i in indices if i not in set(ordered)]
                            ordered.extend(rest[: max_rows - len(ordered)])

                        indices = ordered[:max_rows]
            except Exception:
                # On any failure, fallback to sequential slice
                indices = indices[:max_rows]

            samples = [(inputs[i], outputs[i], scores[i]) for i in indices]
            return samples

        def _filter_rollout(batch):
            """Filter rollout groups based on in-group statistics.
            Compatible with serial branching where each env may have multiple responses.
            """
            rollout_filter_ratio = self.config.actor_rollout_ref.rollout.rollout_filter_ratio
            num_groups, group_size = self.config.es_manager.train.env_groups, self.config.es_manager.train.group_size

            # 1) Optional sample-level filtering for serial generation: remove first branch if success==1
            serial_env = os.environ.get('ENABLE_SERIAL_GENERATION', None)
            enable_serial = False
            if serial_env is not None:
                enable_serial = (str(serial_env).strip() == '1')
            elif hasattr(self.config.agent_proxy, 'enable_serial_generation'):
                enable_serial = bool(getattr(self.config.agent_proxy, 'enable_serial_generation', False))

            # user-configurable flag to control whether to drop first successful branch samples in serial mode
            filter_first_branch_success = True
            try:
                filter_first_branch_success = bool(getattr(self.config.actor_rollout_ref.rollout, 'filter_first_branch_success', True))
            except Exception:
                filter_first_branch_success = True
            # optional: when enabled, after identifying the kept "correct first branch" per group,
            # drop ALL samples in that group whose reply text equals the kept first-branch text (including the first one)
            drop_all_same_as_first_success = False
            try:
                drop_all_same_as_first_success = bool(getattr(self.config.actor_rollout_ref.rollout, 'drop_all_same_as_first_success', False))
            except Exception:
                drop_all_same_as_first_success = False

            removed_first_branch = 0
            if enable_serial and filter_first_branch_success:
                env_ids = batch.non_tensor_batch.get("env_ids")
                group_ids = batch.non_tensor_batch.get("group_ids")
                success = batch.non_tensor_batch.get("success")
                if env_ids is not None and group_ids is not None and success is not None:
                    # convert to python lists for easy grouping
                    if hasattr(env_ids, 'tolist'):
                        env_ids_list = env_ids.tolist()
                    else:
                        env_ids_list = list(env_ids)
                    if hasattr(group_ids, 'tolist'):
                        group_ids_list = group_ids.tolist()
                    else:
                        group_ids_list = list(group_ids)
                    if hasattr(success, 'tolist'):
                        success_list = success.tolist()
                    else:
                        success_list = list(success)

                    # 目标：每个问题组(group_id)内，若存在多个“某 env 的首分支且成功”的样本，只保留其中一个，删除其余
                    keep_mask = [True] * len(env_ids_list)
                    seen_env_first_index: dict[tuple, int] = {}
                    # 收集候选：按 group_id 归类所有“首分支且成功”的样本索引
                    candidates_by_gid: dict[int, list[int]] = {}
                    for i, (gid, eid, succ) in enumerate(zip(group_ids_list, env_ids_list, success_list)):
                        key = (gid, eid)
                        if key not in seen_env_first_index:
                            seen_env_first_index[key] = i  # 记录该 env 的首个样本位置
                            if float(succ) >= 1.0:
                                # 首分支且成功 -> 作为候选
                                try:
                                    _gid = int(gid)
                                except Exception:
                                    _gid = gid
                                candidates_by_gid.setdefault(_gid, []).append(i)

                    # 对每个 group_id，保留一个候选（取出现最早的一个），其余标记删除
                    removed_records = []
                    kept_records = []
                    for gid, idx_list in candidates_by_gid.items():
                        if not idx_list:
                            continue
                        idx_list_sorted = sorted(idx_list)  # 按 batch 顺序
                        keep_idx = idx_list_sorted[0]
                        kept_records.append((keep_idx, gid, int(env_ids_list[keep_idx]) if hasattr(env_ids_list[keep_idx], '__int__') else env_ids_list[keep_idx]))
                        for rm_idx in idx_list_sorted[1:]:
                            keep_mask[rm_idx] = False
                            removed_first_branch += 1
                            try:
                                _eid = int(env_ids_list[rm_idx])
                            except Exception:
                                _eid = env_ids_list[rm_idx]
                            removed_records.append((rm_idx, gid, _eid))

                    # 日志：打印保留与删除情况
                    for (k_idx, k_gid, k_eid) in kept_records:
                        print(f"[debug] Keep first-branch success: idx={k_idx}, group_id={k_gid}, env_id={k_eid}")
                    for (r_idx, r_gid, r_eid) in removed_records:
                        print(f"[debug] Remove first-branch success (excess in group): idx={r_idx}, group_id={r_gid}, env_id={r_eid}")

                    # 可选：删除与“被保留的正确第一分支”文本相同的所有回复（包括它本身）
                    dropped_same_as_first = 0
                    if drop_all_same_as_first_success and kept_records:
                        try:
                            # 解码所有回复文本
                            resp_ids = batch.batch.get("responses", None)
                            if resp_ids is not None:
                                resp_texts = self.tokenizer.batch_decode(resp_ids, skip_special_tokens=True)
                            else:
                                resp_texts = None
                        except Exception as e:
                            print(f"[warn] decode responses failed in same-as-first filter: {e}")
                            resp_texts = None

                        if resp_texts is not None:
                            # 为每个组取被保留样本的文本作为基准
                            base_text_by_gid: Dict[int, str] = {}
                            for (k_idx, k_gid, _k_eid) in kept_records:
                                try:
                                    base_text_by_gid[int(k_gid)] = resp_texts[k_idx]
                                except Exception:
                                    base_text_by_gid[k_gid] = resp_texts[k_idx]

                            # 在同组内删除所有与基准文本相同的样本（包括基准本身）
                            for j, (gid, txt) in enumerate(zip(group_ids_list, resp_texts)):
                                try:
                                    _gid = int(gid)
                                except Exception:
                                    _gid = gid
                                base_txt = base_text_by_gid.get(_gid, None)
                                if base_txt is None:
                                    continue
                                if txt == base_txt and keep_mask[j]:
                                    keep_mask[j] = False
                                    dropped_same_as_first += 1
                                    removed_first_branch += 1
                                    try:
                                        _eid = int(env_ids_list[j])
                                    except Exception:
                                        _eid = env_ids_list[j]
                                    print(f"[debug] Remove due to same-as-kept-first: idx={j}, group_id={_gid}, env_id={_eid}")
                        print(f"[debug] Total same-as-first removed: {dropped_same_as_first}")

                    # 应用掩码
                    if removed_first_branch > 0:
                        mask_tensor = torch.tensor(keep_mask, dtype=torch.bool)
                        batch.batch = batch.batch[mask_tensor]
                        for key, value in list(batch.non_tensor_batch.items()):
                            if isinstance(value, np.ndarray):
                                batch.non_tensor_batch[key] = value[keep_mask]
                            else:
                                batch.non_tensor_batch[key] = [v for v, m in zip(value, keep_mask) if m]
                        print(f"[debug] Total first-branch success removed (excess): {removed_first_branch}")

            # 2) Group-level filtering as before (std or std_rev) if ratio<1
            flat_scores = batch.batch["original_rm_scores"].sum(dim=-1)  # shape: [curr_batch_size]
            batch_size = flat_scores.shape[0]
            base_count = num_groups * group_size

            metrics: Dict[str, Any] = {}
            # If batch is perfectly divisible, use fast reshape path; else compute stats per-group dynamically
            if batch_size % base_count == 0:
                branch_factor = batch_size // base_count  # >=1
                effective_group_size = group_size * branch_factor
                rm_scores = flat_scores.view(num_groups, effective_group_size)
                in_group_std = rm_scores.std(dim=-1)
                in_group_max = rm_scores.max(dim=-1).values
                in_group_mean = rm_scores.mean(dim=-1)

                metrics.update({
                    "rollout/in_group_std": in_group_std.mean(),
                    "rollout/in_group_max": in_group_max.mean(),
                    "rollout/in_group_mean": in_group_mean.mean(),
                })

                if rollout_filter_ratio == 1:
                    if removed_first_branch:
                        metrics["rollout/first_branch_removed"] = float(removed_first_branch)
                    # chosen_* equals overall since no further filtering
                    metrics.update({
                        "rollout/chosen_in_group_std": in_group_std.mean(),
                        "rollout/chosen_in_group_max": in_group_max.mean(),
                        "rollout/chosen_in_group_mean": in_group_mean.mean(),
                    })
                    return batch, metrics

                if self.config.actor_rollout_ref.rollout.rollout_filter_type == "std_rev":
                    top_groups = (-in_group_std).topk(int(rollout_filter_ratio * num_groups)).indices
                elif self.config.actor_rollout_ref.rollout.rollout_filter_type == "std":
                    top_groups = in_group_std.topk(int(rollout_filter_ratio * num_groups)).indices
                else:
                    raise ValueError(f"Invalid rollout filter type: {self.config.actor_rollout_ref.rollout.rollout_filter_type}")

                mask = torch.zeros(num_groups, dtype=torch.bool)
                mask[top_groups] = True
                mask = mask.unsqueeze(1).expand(-1, effective_group_size).flatten()

                batch.batch = batch.batch[mask]
                for key, value in batch.non_tensor_batch.items():
                    if isinstance(value, np.ndarray):
                        batch.non_tensor_batch[key] = value[mask]
                    else:
                        batch.non_tensor_batch[key] = [v for v, m in zip(value, mask) if m]

                metrics.update({
                    "rollout/chosen_in_group_std": in_group_std[top_groups].mean(),
                    "rollout/chosen_in_group_max": in_group_max[top_groups].mean(),
                    "rollout/chosen_in_group_mean": in_group_mean[top_groups].mean(),
                })
                if removed_first_branch:
                    metrics["rollout/first_branch_removed"] = float(removed_first_branch)
                return batch, metrics
            else:
                # Ragged case: compute stats by grouping using group_ids
                group_ids = batch.non_tensor_batch.get("group_ids")
                if group_ids is None:
                    # cannot compute per-group stats safely; return as-is with metric
                    if removed_first_branch:
                        metrics["rollout/first_branch_removed"] = float(removed_first_branch)
                    return batch, metrics
                if hasattr(group_ids, 'tolist'):
                    gid_list = group_ids.tolist()
                else:
                    gid_list = list(group_ids)
                groups: Dict[int, List[float]] = {}
                for s, gid in zip(flat_scores.tolist(), gid_list):
                    groups.setdefault(int(gid), []).append(float(s))
                std_list = []
                max_list = []
                mean_list = []
                gid_order: List[int] = []
                for gid, vals in groups.items():
                    gid_order.append(int(gid))
                    if len(vals) == 0:
                        continue
                    t = torch.tensor(vals, dtype=torch.float32)
                    std_list.append(t.std())
                    max_list.append(t.max())
                    mean_list.append(t.mean())
                if len(std_list) == 0:
                    if removed_first_branch:
                        metrics["rollout/first_branch_removed"] = float(removed_first_branch)
                    return batch, metrics
                in_group_std = torch.stack(std_list)
                in_group_max = torch.stack(max_list)
                in_group_mean = torch.stack(mean_list)
                metrics.update({
                    "rollout/in_group_std": in_group_std.mean(),
                    "rollout/in_group_max": in_group_max.mean(),
                    "rollout/in_group_mean": in_group_mean.mean(),
                })
                if rollout_filter_ratio == 1:
                    metrics.update({
                        "rollout/chosen_in_group_std": in_group_std.mean(),
                        "rollout/chosen_in_group_max": in_group_max.mean(),
                        "rollout/chosen_in_group_mean": in_group_mean.mean(),
                    })
                    if removed_first_branch:
                        metrics["rollout/first_branch_removed"] = float(removed_first_branch)
                    return batch, metrics

                # Select top groups by std in ragged case: use gid_order to keep same order as stats
                std_vals = in_group_std
                k = max(1, int(rollout_filter_ratio * len(gid_order)))
                if self.config.actor_rollout_ref.rollout.rollout_filter_type == "std_rev":
                    top_idx = (-std_vals).topk(k).indices.tolist()
                elif self.config.actor_rollout_ref.rollout.rollout_filter_type == "std":
                    top_idx = (std_vals).topk(k).indices.tolist()
                else:
                    raise ValueError(f"Invalid rollout filter type: {self.config.actor_rollout_ref.rollout.rollout_filter_type}")
                chosen_gids = set(gid_order[i] for i in top_idx)
                keep_mask = [int(g) in chosen_gids for g in gid_list]
                mask_tensor = torch.tensor(keep_mask, dtype=torch.bool)
                batch.batch = batch.batch[mask_tensor]
                for key, value in batch.non_tensor_batch.items():
                    if isinstance(value, np.ndarray):
                        batch.non_tensor_batch[key] = value[keep_mask]
                    else:
                        batch.non_tensor_batch[key] = [v for v, m in zip(value, keep_mask) if m]
                # metrics for chosen groups
                if removed_first_branch:
                    metrics["rollout/first_branch_removed"] = float(removed_first_branch)
                metrics.update({
                    "rollout/chosen_in_group_std": std_vals[top_idx].mean(),
                    "rollout/chosen_in_group_max": torch.tensor([v for i, v in enumerate(in_group_max) if i in top_idx]).mean(),
                    "rollout/chosen_in_group_mean": torch.tensor([v for i, v in enumerate(in_group_mean) if i in top_idx]).mean(),
                })
                return batch, metrics

        import time
        self.start_time = time.time()
        for step in range(self.total_training_steps):
            # metrics = {}
            timing_raw = {}

            batch: DataProto = DataProto()
            is_last_step = self.global_steps >= self.total_training_steps

            with _timer("step", timing_raw):
                # generate a batch
                with _timer("gen", timing_raw):
                    batch = self.agent_proxy.rollout(batch, val=False)
                    batch, metrics = _filter_rollout(batch)
                    metrics.update({"train/" + key: value for key, value in batch.meta_info["metrics"].items()})

                    # Collect up to 16 samples and log to configured backends (including tensorboard as image table)
                    samples = _process_batch_for_logging(batch, max_rows=16)
                    if samples:
                        # Always include tensorboard backend for training sample tables
                        backends = list(set(self.config.trainer.logger) | {"tensorboard"})
                        self.generations_logger.log(backends, samples, self.global_steps, _type="train")





                if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                    # TODO: check if this is correct. Not tested yer
                    logger.log("[NotImplemented] REMAX implementation is not tested yet in RAGEN. Exiting.")
                    exit()
                    with _timer("gen_max", timing_raw):
                        gen_baseline_batch = deepcopy(batch)
                        gen_baseline_batch.meta_info["do_sample"] = False
                        gen_baseline_output = self.agent_proxy.rollout(gen_baseline_batch, val=False)

                        batch = batch.union(gen_baseline_output)
                        reward_baseline_tensor = self.reward_fn(batch)
                        reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                        batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                        batch.batch["reward_baselines"] = reward_baseline_tensor

                        del gen_baseline_batch, gen_baseline_output

                # batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))],
                                                            # dtype=object)
                # repeat to align with repeated responses in rollout
                # batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                # batch = batch.union(gen_batch_output)

                # NOTE reward normalization already done in ctx_manager, so set group size = 1 here
                batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))],
                                                            dtype=object)
                # batch.non_tensor_batch["uid"] = batch.non_tensor_batch["group_ids"]

                # batch.batch["response_mask"] = compute_response_mask(batch)
                batch.batch["response_mask"] = batch.batch["loss_mask"]
                # balance the number of valid tokens on each dp rank.
                # Note that this breaks the order of data inside the batch.
                # Please take care when you implement group based adv computation such as GRPO and rloo
                if self.config.trainer.balance_batch:
                    self._balance_batch(batch, metrics=metrics)

                # compute global_valid tokens
                batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                if self.use_rm:
                    with _timer("reward", timing_raw):
                    # compute reward model score
                        reward_tensor = self.rm_wg.compute_rm_score(batch)
                        batch = batch.union(reward_tensor)

                if self.config.reward_model.launch_reward_fn_async:
                    future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                else:
                    reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                # recompute old_log_probs
                with _timer("old_log_prob", timing_raw):
                    old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                    batch = batch.union(old_log_prob)
                    avg_old_log_prob = masked_mean(old_log_prob.batch["old_log_probs"], batch.batch["response_mask"])
                    metrics.update({"rollout/old_log_prob": avg_old_log_prob})

                if self.use_reference_policy:
                    # compute reference log_prob
                    with _timer("ref", timing_raw):
                        if not self.ref_in_actor:
                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                        else:
                            ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                        batch = batch.union(ref_log_prob)
                        avg_ref_log_prob = masked_mean(ref_log_prob.batch["ref_log_prob"], batch.batch["response_mask"])
                        metrics.update({"rollout/ref_log_prob": avg_ref_log_prob})

                # compute values
                if self.use_critic:
                    with _timer("values", timing_raw):
                        values = self.critic_wg.compute_values(batch)
                        batch = batch.union(values)

                with _timer("adv", timing_raw):
                    # we combine with rule-based rm
                    reward_extra_infos_dict: dict[str, list]
                    if self.config.reward_model.launch_reward_fn_async:
                        reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                    batch.batch["token_level_scores"] = reward_tensor

                    print(f"{list(reward_extra_infos_dict.keys())=}")
                    if reward_extra_infos_dict:
                        batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                    # compute rewards. apply_kl_penalty if available
                    if self.config.algorithm.use_kl_in_reward:
                        batch, kl_metrics = apply_kl_penalty(batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty, multi_turn=True)
                        metrics.update(kl_metrics)
                    else:
                        batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                    # compute advantages, executed on the driver process

                    norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)  # GRPO adv normalization factor

                    batch = compute_advantage(
                        batch,
                        adv_estimator=self.config.algorithm.adv_estimator,
                        gamma=self.config.algorithm.gamma,
                        lam=self.config.algorithm.lam,
                        num_repeat=self.config.actor_rollout_ref.rollout.n,
                        norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                        multi_turn=True,
                        high_level_gamma=self.config.algorithm.high_level_gamma,
                        bi_level_gae=self.config.algorithm.bi_level_gae,
                    )

                ##### A very different setting, just here for testing: Can I normalize the advantages to have a mean of 0?
                if self.config.algorithm.adv_estimator == AdvantageEstimator.GRPO and self.config.grpo_advantage_length_weight:
                    response_mask = batch.batch["response_mask"]
                    advantages = batch.batch["advantages"]
                    response_relative_lengths = (torch.sum(response_mask, dim=-1) + 1e-6) / torch.sum(response_mask, dim=-1).float().mean()
                    advantages = advantages / response_relative_lengths.unsqueeze(-1) 
                    batch.batch["advantages"] = advantages

                # update critic
                if self.use_critic:
                    with _timer("update_critic", timing_raw):
                        critic_output = self.critic_wg.update_critic(batch)
                    critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                    metrics.update(critic_output_metrics)

                # implement critic warmup
                if self.config.trainer.critic_warmup <= self.global_steps:
                    # update actor
                    with _timer("update_actor", timing_raw):
                        batch.meta_info["multi_turn"] = True
                        actor_output = self.actor_rollout_wg.update_actor(batch)
                    actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                    metrics.update(actor_output_metrics)

                # Log rollout generations if enabled
                rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                if rollout_data_dir:
                    with _timer("dump_rollout_generations", timing_raw):
                        print(batch.batch.keys())
                        inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
                        outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                        scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                        self._dump_generations(
                            inputs=inputs,
                            outputs=outputs,
                            scores=scores,
                            reward_extra_infos_dict=reward_extra_infos_dict,
                            dump_path=rollout_data_dir,
                        )

                # validate
                if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0):
                    with _timer("testing", timing_raw):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                if self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                    with _timer("save_checkpoint", timing_raw):
                        self._save_checkpoint()

            # collect metrics
            metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
            metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
            # TODO: implement actual tflpo and theoretical tflpo
            n_gpus = self.resource_pool_manager.get_n_gpus()
            metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

            # add another timing metric: total time
            metrics.update({"timing_s/total": time.time() - self.start_time})
            # TODO: make a canonical logger that supports various backend
            logger.log(data=metrics, step=self.global_steps)

            if is_last_step:
                pprint(f"Final validation metrics: {last_val_metrics}")
                progress_bar.close()
                return

            progress_bar.update(1)
            self.global_steps += 1
