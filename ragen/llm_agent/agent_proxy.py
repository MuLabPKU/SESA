from .ctx_manager import ContextManager
from .es_manager import EnvStateManager
from vllm import LLM, SamplingParams
from verl.single_controller.ray.base import RayWorkerGroup
from transformers import AutoTokenizer, AutoModelForCausalLM
from verl import DataProto
import hydra
import os
from typing import List, Dict
import numpy as np
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from .base_llm import ConcurrentLLM
# import time


class VllmWrapperWg: # Thi is a developing class for eval and test
	def __init__(self, config, tokenizer):
		self.config = config
		self.tokenizer = tokenizer
		model_name = config.actor_rollout_ref.model.path
		ro_config = config.actor_rollout_ref.rollout
		self.llm = LLM(
			model_name,
            enable_sleep_mode=True,
            tensor_parallel_size=ro_config.tensor_model_parallel_size,
            dtype=ro_config.dtype,
            enforce_eager=ro_config.enforce_eager,
            gpu_memory_utilization=ro_config.gpu_memory_utilization,
            disable_custom_all_reduce=True,
            # disable_mm_preprocessor_cache=True,
            skip_tokenizer_init=False,
            max_model_len=ro_config.max_model_len,
            disable_log_stats=ro_config.disable_log_stats,
            max_num_batched_tokens=ro_config.max_num_batched_tokens,
            enable_chunked_prefill=ro_config.enable_chunked_prefill,
            enable_prefix_caching=True,
			trust_remote_code=True,
		)
		print("LLM initialized")
		self.sampling_params = SamplingParams(
			max_tokens=ro_config.response_length,
			temperature=ro_config.val_kwargs.temperature,
			top_p=ro_config.val_kwargs.top_p,
			top_k=ro_config.val_kwargs.top_k,
			# min_p=0.1,
		)

	def generate_sequences(self, lm_inputs: DataProto):
		"""
		Convert the input ids to text, and then generate the sequences. Finally create a dataproto. 
		This aligns with the verl Worker Group interface.
		"""
		# NOTE: free_cache_engine is not used in the vllm wrapper. Only used in the verl vllm.
		# cache_action = lm_inputs.meta_info.get('cache_action', None)

		input_ids = lm_inputs.batch['input_ids']
		input_texts = self.tokenizer.batch_decode(input_ids, skip_special_tokens=False)
		input_texts = [i.replace("<|endoftext|>", "") for i in input_texts]

		outputs = self.llm.generate(input_texts, sampling_params=self.sampling_params)
		texts = [output.outputs[0].text for output in outputs] 
		lm_outputs = DataProto()
		lm_outputs.non_tensor_batch = {
			'response_texts': texts,
			'env_ids': lm_inputs.non_tensor_batch['env_ids'],
			'group_ids': lm_inputs.non_tensor_batch['group_ids']
		} # this is a bit hard-coded to bypass the __init__ check in DataProto
		lm_outputs.meta_info = lm_inputs.meta_info

		return lm_outputs
	
class ApiCallingWrapperWg:
    """Wrapper class for API-based LLM calls that fits into the VERL framework"""
    
    def __init__(self, config, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        model_info = config.model_info[config.model_config.model_name]
        self.llm_kwargs = model_info.generation_kwargs
        
        
        self.llm = ConcurrentLLM(
			provider=model_info.provider_name,
            model_name=model_info.model_name,
            max_concurrency=config.model_config.max_concurrency
        )
        
        print(f'API-based LLM ({model_info.provider_name} - {model_info.model_name}) initialized')


    def generate_sequences(self, lm_inputs: DataProto) -> DataProto:
        """
        Convert the input ids to text, make API calls to generate responses, 
        and create a DataProto with the results.
        """

        messages_list = lm_inputs.non_tensor_batch['messages_list'].tolist()
        results, failed_messages = self.llm.run_batch(
            messages_list=messages_list,
            **self.llm_kwargs
        )
        assert not failed_messages, f"Failed to generate responses for the following messages: {failed_messages}"

        texts = [result["response"] for result in results]
        print(f'[DEBUG] texts: {texts}')
        lm_outputs = DataProto()
        lm_outputs.non_tensor_batch = {
			'response_texts': texts,
			'env_ids': lm_inputs.non_tensor_batch['env_ids'],
			'group_ids': lm_inputs.non_tensor_batch['group_ids']
		} # this is a bit hard-coded to bypass the __init__ check in DataProto
        lm_outputs.meta_info = lm_inputs.meta_info
        
        return lm_outputs

class LLMAgentProxy:
	"""
	The proxy means the llm agent is trying to generate some rollout **at this time**, **at this model state**, **at this env state from the env config**
	"""
	def __init__(self, config, actor_rollout_wg, tokenizer):
		self.config = config
		self.train_ctx_manager = ContextManager(config, tokenizer, mode="train")
		self.train_es_manager = EnvStateManager(config, mode="train")
		self.val_ctx_manager = ContextManager(config, tokenizer, mode="val")
		self.val_es_manager = EnvStateManager(config, mode="val")
		self.actor_wg = actor_rollout_wg
		self.tokenizer = tokenizer

		# For WebShop tasks, pre-create an EnvStateManager pool to avoid deepcopy cloning during serial branching
		self._is_webshop = self._is_webshop_task()
		self._serial_env_pools = {"train": [], "val": []}
		self._pool_in_use = {"train": [], "val": []}
		if self._is_webshop:
			try:
				branch_cap = int(getattr(self.config.agent_proxy, 'serial_branch_cap', 4))
			except Exception:
				branch_cap = 4
			# pre-create a pool for train/val, size equals branch_cap (max concurrent branches kept)
			self._ensure_env_pool(mode="train", size=branch_cap)
			self._ensure_env_pool(mode="val", size=max(1, branch_cap))

	def generate_sequences(self, lm_inputs: DataProto):
		# TODO: add kv cache both for the vllm wrapper here and for verl vllm.
		if isinstance(self.actor_wg, RayWorkerGroup):
			# Ensure non_tensor_batch fields are numpy arrays (dtype=object), as required by DataProto.chunk
			ntb = lm_inputs.non_tensor_batch
			if ntb is not None:
				for k in ["env_ids", "group_ids", "messages_list"]:
					if k in ntb and not isinstance(ntb[k], np.ndarray):
						ntb[k] = np.array(ntb[k], dtype=object)
			padded_lm_inputs, pad_size = pad_dataproto_to_divisor(lm_inputs, self.actor_wg.world_size)
			padded_lm_outputs = self.actor_wg.generate_sequences(padded_lm_inputs)
			lm_outputs = unpad_dataproto(padded_lm_outputs, pad_size=pad_size)
			lm_outputs.meta_info = lm_inputs.meta_info
			lm_outputs.non_tensor_batch = lm_inputs.non_tensor_batch
		elif isinstance(self.actor_wg, VllmWrapperWg) or isinstance(self.actor_wg, ApiCallingWrapperWg):
			lm_outputs = self.actor_wg.generate_sequences(lm_inputs)
		else:
			raise ValueError(f"Unsupported actor worker type: {type(self.actor_wg)}")

		return lm_outputs

	def rollout(self, dataproto: DataProto, val=False):
		es_manager = self.val_es_manager if val else self.train_es_manager
		ctx_manager = self.val_ctx_manager if val else self.train_ctx_manager
		print("dataproto:", dataproto)
		# exit(0)
		
		# Check if serial generation is enabled (config first, env var can override)
		enable_serial_generation = bool(getattr(self.config.agent_proxy, 'enable_serial_generation', False))
		env_override = os.environ.get('ENABLE_SERIAL_GENERATION', None)
		if env_override is not None:
			if env_override.lower() in ('1', 'true', 'yes', 'on'):
				enable_serial_generation = True
			elif env_override.lower() in ('0', 'false', 'no', 'off'):
				enable_serial_generation = False
		# 验证阶段始终使用原始（非串行）生成逻辑（强制覆盖环境变量/配置）
		if val:
			enable_serial_generation = False
		
		if enable_serial_generation:
			print("[info] Using serial generation for rollouts.")
			return self._rollout_with_serial_generation(dataproto, val, es_manager, ctx_manager)
		else:
			return self._rollout_original(dataproto, val, es_manager, ctx_manager)

	def _rollout_original(self, dataproto: DataProto, val: bool, es_manager, ctx_manager):
		"""Original rollout logic"""
		env_outputs = es_manager.reset()

		for i in range(self.config.agent_proxy.max_turn):
			lm_inputs: DataProto = ctx_manager.get_lm_inputs(env_outputs, prepare_for_update=False)
			lm_inputs.meta_info = dataproto.meta_info # TODO: setup vllm early stop when max length is reached. make sure this can be done
			lm_outputs: DataProto = self.generate_sequences(lm_inputs)
			env_inputs: List[Dict] = ctx_manager.get_env_inputs(lm_outputs)
			env_outputs: List[Dict] = es_manager.step(env_inputs)
			if len(env_outputs) == 0: # all finished
				break
		rollout_states = es_manager.get_rollout_states() 
		rollouts = ctx_manager.formulate_rollouts(rollout_states)
		# self.tokenizer.batch_decode(rollouts.batch['input_ids'], skip_special_tokens=False) # see all the trajectories
		return rollouts

	def _rollout_with_serial_generation(self, dataproto: DataProto, val: bool, es_manager, ctx_manager):
		"""Rollout logic with serial generation: generates 2^n responses for n turns"""
		from copy import deepcopy
		
		# WebShop-specific: avoid deepcopy by using a pre-initialized pool of EnvStateManagers and replaying history
		if self._is_webshop:
			mode = "val" if val else "train"
			# Prepare pool for this rollout (deterministic same seed across managers)
			self._prepare_pool_for_new_rollout(mode=mode)
			# active trajectories start with one allocated manager
			first_mgr = self._alloc_es_manager(mode)
			first_env_outputs = self._collect_active_env_outputs(first_mgr)
			active_trajectories = [{'es_manager': first_mgr, 'env_outputs': first_env_outputs}]
		else:
			# Track multiple parallel trajectories (non-WebShop: OK to deepcopy)
			active_trajectories = [{'es_manager': es_manager, 'env_outputs': es_manager.reset()}]
		# Max number of branches to keep (cap total responses)
		# If validation, force cap to 1 to avoid branching
		branch_cap = 1 if val else int(getattr(self.config.agent_proxy, 'serial_branch_cap', 4))
		# Number of branches per trajectory we try to create this turn (>=1). Default 2 for backward compatibility.
		branch_num = int(getattr(self.config.agent_proxy, 'serial_branch_num', 2))
		# Env var override if provided
		_env_k = os.environ.get('SERIAL_BRANCH_NUM', None)
		if _env_k is not None:
			try:
				branch_num = max(1, int(_env_k))
			except Exception:
				pass
		print(f"[info] Serial generation with up to {branch_num} branches per trajectory, total cap {branch_cap}.")
		for turn_idx in range(self.config.agent_proxy.max_turn):
			new_trajectories = []
			curr = len(active_trajectories)
			# Decide branching scheme for this layer
			if curr == 0:
				break
			# If we already reached the cap, do not increase number of branches further
			if curr >= branch_cap or branch_num <= 1:
				branch_plan = [1] * curr  # one continuation per trajectory
			else:
				# Generalize to K-way branching with total cap constraint.
				# Target total after branching:
				target_total = min(curr * branch_num, branch_cap)
				extra = target_total - curr  # how many extra branches beyond the base 1 per trajectory
				branch_plan = [1] * curr
				# Distribute "extra" across trajectories up to (branch_num-1) per trajectory
				for i in range(curr):
					if extra <= 0:
						break
					add = min(branch_num - 1, extra)
					branch_plan[i] += add
					extra -= add
			
			for traj_idx, trajectory in enumerate(active_trajectories):
				current_es_manager = trajectory['es_manager']
				# Ensure env_outputs reflect current active envs
				env_outputs = trajectory['env_outputs']
				if self._is_webshop:
					# Re-collect active env outputs from manager state to stay consistent
					env_outputs = self._collect_active_env_outputs(current_es_manager)
				
				if len(env_outputs) == 0:  # This trajectory finished
					new_trajectories.append(trajectory)
					continue
				
				# Generate inputs for this state
				lm_inputs: DataProto = ctx_manager.get_lm_inputs(env_outputs, prepare_for_update=False)
				lm_inputs.meta_info = dataproto.meta_info
				# Decide how many options to branch for this trajectory
				options_this_traj = branch_plan[traj_idx]
				if options_this_traj == 1:
					# Single continuation: generate once and move on
					if self._is_webshop:
						branch_es_manager = current_es_manager  # reuse same manager
					else:
						branch_es_manager = self._clone_environment_manager(current_es_manager)
					first_inputs = self._modify_inputs_for_serial_generation(lm_inputs, option_idx=0)
					lm_outputs_first: DataProto = self.generate_sequences(first_inputs)
					env_inputs_first: List[Dict] = ctx_manager.get_env_inputs(lm_outputs_first)
					branch_env_outputs: List[Dict] = branch_es_manager.step(env_inputs_first)
					new_trajectories.append({'es_manager': branch_es_manager, 'env_outputs': branch_env_outputs})
				else:
					# Multi-branch continuation (K branches). The k-th branch will see previous k-1 answers and be prompted to differ.
					# (1) First branch
					if self._is_webshop:
						branch_es_manager_1 = current_es_manager  # keep current as first branch
					else:
						branch_es_manager_1 = self._clone_environment_manager(current_es_manager)
					first_inputs = self._modify_inputs_for_serial_generation(lm_inputs, option_idx=0)
					lm_outputs_first: DataProto = self.generate_sequences(first_inputs)
					env_inputs_first: List[Dict] = ctx_manager.get_env_inputs(lm_outputs_first)
					branch_env_outputs_1: List[Dict] = branch_es_manager_1.step(env_inputs_first)
					new_trajectories.append({'es_manager': branch_es_manager_1, 'env_outputs': branch_env_outputs_1})
					# 准备每个样本的“前序回答”文本列表，供后续分支提示引用（第2..K个）
					prev_texts_per_sample = [
						[item.get('llm_raw_response', item.get('llm_response'))]
						for item in env_inputs_first
					]
					# (2..options_this_traj) Subsequent branches
					for opt_j in range(1, options_this_traj):
						if self._is_webshop:
							branch_es_manager_j = self._alloc_es_manager("val" if val else "train")
							# Reconstruct the manager to the pre-branch state
							self._reconstruct_manager_to(src_manager=current_es_manager, tgt_manager=branch_es_manager_j)
						else:
							branch_es_manager_j = self._clone_environment_manager(current_es_manager)
						# 为第 opt_j 个分支，提示中提供前 opt_j 个回答（每样本一个列表）
						second_inputs = self._modify_inputs_for_serial_generation(
							lm_inputs, option_idx=opt_j, prev_responses=prev_texts_per_sample
						)
						lm_outputs_second: DataProto = self.generate_sequences(second_inputs)
						env_inputs_second: List[Dict] = ctx_manager.get_env_inputs(lm_outputs_second)
						branch_env_outputs_j: List[Dict] = branch_es_manager_j.step(env_inputs_second)
						new_trajectories.append({'es_manager': branch_es_manager_j, 'env_outputs': branch_env_outputs_j})
						# 追加本次回答到“前序列表”，供后面的分支使用
						for k_idx, item in enumerate(env_inputs_second):
							resp_k = item.get('llm_raw_response', item.get('llm_response'))
							prev_texts_per_sample[k_idx].append(resp_k)
			
			active_trajectories = new_trajectories
			
			# Check if all trajectories finished
			if all(len(traj['env_outputs']) == 0 for traj in active_trajectories):
				break
		
		# Collect all rollout states from all trajectory branches
		all_rollout_states = []
		for trajectory in active_trajectories:
			branch_states = trajectory['es_manager'].get_rollout_states()
			all_rollout_states.extend(branch_states)
		
		# Formulate combined rollouts
		rollouts = ctx_manager.formulate_rollouts(all_rollout_states)
		# Release pool allocations when using WebShop pool
		if self._is_webshop:
			self._release_pool("val" if val else "train")
		return rollouts

	def _is_webshop_task(self) -> bool:
		"""Detect whether any configured env tag denotes a WebShop task."""
		try:
			tags_train = list(getattr(self.config.es_manager.train.env_configs, 'tags', []))
			tags_val = list(getattr(self.config.es_manager.val.env_configs, 'tags', []))
			tags = [str(t) for t in (tags_train + tags_val)]
			return any("webshop" in t.lower() for t in tags)
		except Exception:
			return False

	def _ensure_env_pool(self, mode: str, size: int):
		"""Pre-create EnvStateManager pool for the given mode (train/val)."""
		pool = self._serial_env_pools.get(mode, [])
		if len(pool) >= size:
			self._pool_in_use[mode] = [False] * len(pool)
			return
		# Create missing instances
		missing = size - len(pool)
		for _ in range(missing):
			pool.append(EnvStateManager(self.config, mode=mode))
		self._serial_env_pools[mode] = pool
		self._pool_in_use[mode] = [False] * len(pool)

	def _prepare_pool_for_new_rollout(self, mode: str):
		"""Reset all managers in the pool with the same seed; return env_outputs for the first manager."""
		pool = self._serial_env_pools[mode]
		assert len(pool) > 0, f"Env pool for {mode} is empty"
		# Compute a deterministic seed consistent with the base manager's policy if available
		base_mgr = pool[0]
		seed = None
		try:
			base_seed = getattr(base_mgr, 'base_seed', None)
			seed_counter = getattr(base_mgr, 'seed_counter', 0)
			if base_seed is not None:
				seed = int(base_seed + seed_counter)
		except Exception:
			seed = None
		if seed is None:
			import random
			seed = random.randint(0, 10**9)
		# Reset all with the same seed
		first_outputs = None
		for i, mgr in enumerate(pool):
			outs = mgr.reset(seed=seed)
			if i == 0:
				first_outputs = outs
		# Reset in-use flags for this rollout
		self._pool_in_use[mode] = [False] * len(pool)
		return first_outputs

	def _alloc_es_manager(self, mode: str) -> EnvStateManager:
		"""Allocate a free EnvStateManager from pool."""
		pool = self._serial_env_pools[mode]
		flags = self._pool_in_use[mode]
		for i, used in enumerate(flags):
			if not used:
				flags[i] = True
				return pool[i]
		raise RuntimeError(f"No free EnvStateManager available in pool for mode {mode}")

	def _release_pool(self, mode: str):
		"""Mark all managers in the pool as free after rollout finishes."""
		if mode in self._pool_in_use:
			self._pool_in_use[mode] = [False] * len(self._pool_in_use[mode])

	def _collect_active_env_outputs(self, es_manager: EnvStateManager) -> List[Dict]:
		"""Collect current active env_outputs from manager's rollout_cache (not done envs)."""
		active = []
		for entry, cache in zip(es_manager.envs, es_manager.rollout_cache):
			status = entry['status']
			if not (status.terminated or status.truncated):
				active.append(cache)
		return active

	def _reconstruct_manager_to(self, src_manager: EnvStateManager, tgt_manager: EnvStateManager):
		"""Bring tgt_manager to the same state as src_manager by replaying recorded actions."""
		# Determine initial seed from source (minimum across envs equals the base seed used at reset)
		try:
			seed0 = min(e['status'].seed for e in src_manager.envs)
		except Exception:
			seed0 = None
		# Reset target to the same seed
		tgt_manager.reset(seed=seed0)
		# Replay actions per env from history
		for env_id, cache in enumerate(src_manager.rollout_cache):
			for step_rec in cache['history'][:-1]:  # exclude the last state-only entry
				acts = step_rec.get('actions', [])
				if not acts:
					continue
				env_input = {
					'env_id': env_id,
					'llm_response': step_rec.get('llm_response', ''),
					'llm_raw_response': step_rec.get('llm_raw_response', ''),
					'actions': acts,
				}
				# Apply step; we don't need the return value here
				tgt_manager.step([env_input])

	def _clone_environment_manager(self, es_manager):
		"""Create a deep copy of the environment manager for branching"""
		import copy
		# Create a deep copy of the environment manager
		cloned_manager = copy.deepcopy(es_manager)
		return cloned_manager

	def _modify_inputs_for_serial_generation(self, lm_inputs: DataProto, option_idx: int, prev_responses: List[str] | List[List[str]] | None = None):
		"""Modify LM inputs to encourage different responses for serial generation"""
		from copy import deepcopy
		
		modified_inputs = deepcopy(lm_inputs)
		
		# For API-based generation, modify the messages
		if 'messages_list' in modified_inputs.non_tensor_batch:
			# Ensure we work on a Python list, then convert back to np.array afterward
			messages_list = modified_inputs.non_tensor_batch['messages_list'].tolist() if isinstance(modified_inputs.non_tensor_batch['messages_list'], np.ndarray) else list(modified_inputs.non_tensor_batch['messages_list'])
			for idx, messages in enumerate(messages_list):
				if messages and len(messages) > 0:
					# Add instruction to the last user message to encourage diversity
					last_msg = messages[-1]
					if last_msg['role'] == 'user':
						if option_idx == 0:
							# last_msg['content'] += "\n\n[Instruction: Provide your first most likely response.]"
							pass
							# last_msg['content'] += "\n\n[Instruction: Your action must be Down.]"
						else:
							prev_text_unit = None
							if prev_responses is not None and idx < len(prev_responses):
								prev_text_unit = prev_responses[idx]
							# 在提示中显式引用前若干次回答，要求生成不同答案
							if prev_text_unit is None:
								last_msg['content'] += "\n\n[Instruction: Consider an alternative approach and provide a different response than your previous ones. Do not repeat the same actions.]"
							else:
								# prev_text_unit 可能是 str 或 List[str]
								if isinstance(prev_text_unit, list):
									# 合并多个历史回答
									joined = "\n".join([str(t) for t in prev_text_unit])
									ctx_block = f"[Context: Your previous answers were:\n{joined}\n]"
									print(f"[debug] {ctx_block}")
								else:
									ctx_block = f"[Context: Your previous answer was: {prev_text_unit}\nThese answers are all **wrong**.]"
								last_msg['content'] += f"\n\n{ctx_block}\n[Instruction: Provide a **different** valid response (do not repeat previous answers), still strictly follow the output format. You can change the the first number, or change '+' to '-', or change '-' to '+'.]"
								# last_msg['content'] += f"\n\n[Context: Your previous answer was: {prev_text}]\n[Instruction: Your last answer was **wrong**. Provide a **different** valid response (do not repeat previous actions), still strictly follow the output format.]"
        						# last_msg['content'] += "\n\n[Instruction: Your action must be Down.]"
			# Convert back to numpy array (dtype=object) to satisfy DataProto requirements
			modified_inputs.non_tensor_batch['messages_list'] = np.array(messages_list, dtype=object)

			# IMPORTANT: For token-based backends (Ray/vLLM), we must re-encode input tensors from updated messages
			try:
				llm_input_texts = []
				for messages in messages_list:
					# Align with ContextManager.get_lm_inputs(..., prepare_for_update=False)
					# print(text)
					text = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
					# print(text)
					if self.config.agent_proxy.enable_think:
						text += "<think>"
					else:
						text += "<answer>"
					llm_input_texts.append(text)

				encoded = self.tokenizer(llm_input_texts, return_tensors="pt", padding=True, padding_side="left", truncation=False)
				input_ids = encoded.input_ids
				attention_mask = encoded.attention_mask
				position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)
				# Update batch tensors using a minimal TensorDict shim to keep DataProto length semantics
				class _TensorDictShim(dict):
					def __init__(self, data=None, batch_size=None):
						super().__init__(data or {})
						self.batch_size = (batch_size,) if batch_size is not None else None
				if modified_inputs.batch is None or not hasattr(modified_inputs.batch, 'batch_size'):
					modified_inputs.batch = _TensorDictShim({}, batch_size=input_ids.shape[0])
				modified_inputs.batch["input_ids"] = input_ids
				modified_inputs.batch["attention_mask"] = attention_mask
				modified_inputs.batch["position_ids"] = position_ids
				modified_inputs.batch["responses"] = input_ids[:, 1:]
			except Exception as e:
				print(f"[warn] Re-encode after serial-gen modification failed: {e}")
		
		# For token-based generation, we could modify the input_ids, but that's more complex
		# For now, we rely on temperature sampling to get diversity
		
		return modified_inputs

@hydra.main(version_base=None, config_path="../../config", config_name="base")
def main(config):
	# detect config name from python -m ragen.llm_agent.agent_proxy --config_name frozen_lake
	os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
	os.environ["CUDA_VISIBLE_DEVICES"] = str(config.system.CUDA_VISIBLE_DEVICES)
	tokenizer = AutoTokenizer.from_pretrained(config.actor_rollout_ref.model.path)
	actor_wg = VllmWrapperWg(config, tokenizer)
	proxy = LLMAgentProxy(config, actor_wg, tokenizer)
	import time
	for _ in range(3):
		start_time = time.time()
		rollouts = proxy.rollout(DataProto(batch=None, non_tensor_batch=None, meta_info={'eos_token_id': 151645, 'pad_token_id': 151643, 'recompute_log_prob': False, 'do_sample':config.actor_rollout_ref.rollout.do_sample, 'validate': True}), val=True)
		end_time = time.time()
		print(f'rollout time: {end_time - start_time} seconds')
		# print rollout rewards from the rm_scores
		rm_scores = rollouts.batch["rm_scores"]
		metrics = rollouts.meta_info["metrics"]
		avg_reward = rm_scores.sum(-1).mean().item()
		print(f'rollout rewards: {avg_reward}')
		print(f'metrics:')
		for k, v in metrics.items():
			print(f'{k}: {v}')

# @hydra.main(version_base=None, config_path="../../config", config_name="evaluate_api_llm")
# def main(config):
# 	# detect config name from python -m ragen.llm_agent.agent_proxy --config_name frozen_lake
# 	tokenizer = AutoTokenizer.from_pretrained(config.actor_rollout_ref.model.path)
# 	actor_wg = ApiCallingWrapperWg(config, tokenizer)
# 	proxy = LLMAgentProxy(config, actor_wg, tokenizer)
# 	import time
# 	start_time = time.time()
# 	rollouts = proxy.rollout(DataProto(batch=None, non_tensor_batch=None, meta_info={'eos_token_id': 151645, 'pad_token_id': 151643, 'recompute_log_prob': False, 'do_sample': False, 'validate': True}), val=True)
# 	print(f'[DEBUG] rollouts: {rollouts}')
# 	end_time = time.time()
# 	print(f'rollout time: {end_time - start_time} seconds')
# 	# print rollout rewards from the rm_scores
# 	rm_scores = rollouts.batch["rm_scores"]
# 	metrics = rollouts.meta_info["metrics"]
# 	avg_reward = rm_scores.sum(-1).mean().item()
# 	print(f'rollout rewards: {avg_reward}')
# 	print(f'metrics:')
# 	for k, v in metrics.items():
# 		print(f'{k}: {v}')



if __name__ == "__main__":
	main()
