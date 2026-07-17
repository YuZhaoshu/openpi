"""
pi0.py
├── make_attn_mask()      # 构造 Transformer attention mask
├── posemb_sincos()       # 把 flow timestep t 编成向量
└── class Pi0
    ├── __init__()        # 搭模型：SigLIP 图像塔 + PaliGemma/Gemma LLM + action head
    ├── embed_prefix()    # 编码视觉 + 语言，作为 prefix tokens
    ├── embed_suffix()    # 编码 state/action/timestep，作为 action expert tokens
    ├── compute_loss()    # 训练时：flow matching loss
    └── sample_actions()  # 推理时：从噪声迭代生成 action chunk
"""

import logging

import einops # ≈ 更可读的 reshape/repeat/transpose
import flax.nnx as nnx # ≈ 类似 PyTorch nn.Module 的新 Flax 模块系统
import flax.nnx.bridge as nnx_bridge # ≈ 把旧 Flax Linen 模块包装成 NNX 模块
import jax # ≈ 随机数、自动微分、控制流、编译
import jax.numpy as jnp # ≈ numpy，但跑在 GPU/TPU 上，支持自动微分/JIT
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0_config
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at

logger = logging.getLogger("openpi")


def make_attn_mask(input_mask, mask_ar):
    """Adapted from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` bool[?B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: bool[?B, N] mask that's true where previous tokens cannot depend on
        it and false where it shares the same attention mask as the previous token.
    """
    # mask_ar 里 True 表示“开启一个新的 attention block”
    # broadcast_to 是 JAX/Numpy 语法，意思是把 mask_ar 扩展成和 input_mask 一样的 shape。
    # input_mask[b, i] 表示第 b 个样本的第 i 个 token 是否有效
    # mask_ar[i] 表示第 i 个 token 是否开启一个新的 attention block
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    # cumsum 是 cumulative sum，累计求和。布尔值参与数值运算时可以理解为： False = 0，True  = 1
    cumsum = jnp.cumsum(mask_ar, axis=1)
    # token i 只能 attend 到 block id <=（小等于） 自己 block id 的 token
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    # 再把 padding token 屏蔽掉。
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None] # “*”：bool mask 的“与“
    # 输出attn_mask: [B, N, N]，结构上允许 attention，并且两个 token 都不是 padding/无效 token
    return jnp.logical_and(attn_mask, valid_mask)


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos, # pos 在本模型里就是 flow matching 的 timestep t，范围大概是 [0, 1]
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


class Pi0(_model.BaseModel):
    def __init__(self, config: pi0_config.Pi0Config, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        # TODO: rewrite gemma in NNX. For now, use bridge.
        # 搭 LLM：
        # 这个 Gemma 模块内部支持同时处理两组 token stream：
        # prefix stream: 图像 + 语言
        # suffix stream: state/action/time
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=config.pi05, # adarms=config.pi05 是 π0.5 的关键差异之一：π0.5 用 AdaRMSNorm 注入 timestep。
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True] if config.pi05 else [False, False])
        # 搭图像 encoder：
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none", # 不是输出一个全局图像向量，而是输出一串 image tokens。
                scan=True,
                dtype_mm=config.dtype,
            ) # 这是 SigLIP 图像塔
        )
        # 初始化图像塔： fake_obs() 来自 config，造一个假的 observation，只是为了知道输入 shape，从而初始化参数。
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        # 把 LLM 和图像塔放一起。
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        if config.pi05: # π0.5: state 通常已经被 transform 离散化/文本化进 prompt； suffix 里不额外加 state token； timestep 通过 AdaRMSNorm 条件注入 action expert
            self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        else: # π0: state 是连续 token，放进 suffix； timestep 和 action token 拼接后过 MLP
            self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)

        # This attribute gets automatically set by model.train() and model.eval().
        self.deterministic = True

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = [] # 哪些 token 有效
        ar_mask = [] # attention 分块规则
        tokens = [] # 真正喂给 Transformer 的 token embeddings
        # embed images
        for name in obs.images:
            # 对每个 camera view，用 SigLIP 编成 image tokens
            # 其中不存在的视角可能由 transform 填零，并用 mask 标记无效
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)

            # 把 image tokens 加进 prefix
            tokens.append(image_tokens)
            # obs.image_masks[name] 原本是 [B]，表示这张图有没有效。
            # 这里扩展成 [B, image_token_len]，表示这张图对应的每个 token 是否有效
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_tokens.shape[1],
                )
            )
            # image tokens attend to each other
            # 这里 False 表示这些 image tokens 在同一个 attention block 里，可以互相 full attention。
            ar_mask += [False] * image_tokens.shape[1]

        # add language (aka tokenized inputs)
        if obs.tokenized_prompt is not None:
            # 这不是跑完整 LLM，只是把 token id 变成 embedding
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            # full attention between image and language inputs
            # 语言 tokens 也和图像 tokens 在同一个 prefix block 里，彼此 full attention
            ar_mask += [False] * tokenized_inputs.shape[1]
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(
        self, obs: _model.Observation, noisy_actions: _model.Actions, timestep: at.Float[at.Array, " b"]
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | None,
    ]:
        input_mask = []
        ar_mask = []
        tokens = []
        if not self.pi05: # 如果使用pi0而不是pi05，就把 state token 加进 suffix
            # add a single state token
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
            # image/language inputs do not attend to state or actions
            ar_mask += [True]

        action_tokens = self.action_in_proj(noisy_actions)
        # embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        if self.pi05:
            # time MLP (for adaRMS)
            time_emb = self.time_mlp_in(time_emb)
            time_emb = nnx.swish(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = nnx.swish(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb
        else:
            # mix timestep + action information using an MLP (no adaRMS)
            time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
            action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        # image/language/state inputs do not attend to action tokens
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        # compute_loss 教模型在任意噪声程度下预测“该往哪走”
        # sample_actions 用这个预测从噪声一步步走回动作
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        batch_shape = actions.shape[:-2]
        # 采样高斯噪声
        noise = jax.random.normal(noise_rng, actions.shape)
        # 采样timestep，从beta分布采样，偏向低t
        # 低t代表接近目标分布，噪声小；高t代表接近噪声分布，噪声大
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        # one big forward pass of prefix + suffix at once
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        # 作用类似 Transformer 里的 positional embedding / RoPE position index。
        # cumsum = [1, 2, 2, 3, 4]
        # positions = [0, 1, 1, 2, 3]
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        # suffix_out 里可能有 state token + action tokens
        # 这里只取最后 action_horizon 个 token，因为这些对应 action tokens
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        return jnp.mean(jnp.square(v_t - u_t), axis=-1)

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
    ) -> _model.Actions:
        observation = _model.preprocess_observation(None, observation, train=False)
        # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
        # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        # first fill KV cache with a forward pass of the prefix: 先处理 prefix
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        # 图像和语言在 denoising 的 10 步里不变，所以先算一次，并缓存 KV。
        # 这样后面每一步只需要重新算 action suffix，省显存和时间。
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            # `suffix_attn_mask` is shape (b, suffix_len, suffix_len) indicating how the suffix tokens can attend to each
            # other
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            # `prefix_attn_mask` is shape (b, suffix_len, prefix_len) indicating how the suffix tokens can attend to the
            # prefix tokens
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            # `combined_mask` is shape (b, suffix_len, prefix_len + suffix_len) indicating how the suffix tokens (which
            # generate the queries) can attend to the full prefix + suffix sequence (which generates the keys and values)
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            assert full_attn_mask.shape == (
                batch_size,
                suffix_tokens.shape[1],
                prefix_tokens.shape[1] + suffix_tokens.shape[1],
            )
            # `positions` is shape (b, suffix_len) indicating the positions of the suffix tokens
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            assert prefix_out is None
            # suffix_out 里可能有 state token + action tokens。
            # 这里只取最后 action_horizon 个 token，因为这些对应 action tokens。
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

            return x_t + dt * v_t, time + dt

        def cond(carry):
            x_t, time = carry
            # robust to floating-point error
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0
