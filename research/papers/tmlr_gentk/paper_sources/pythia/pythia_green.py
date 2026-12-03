"""Hugging Face Pythia adapter for KPFlow's exact layerwise Green operator."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.func import functional_call

from kpflow.layerwise_green import LinearizedLayer, LayerwiseGreenOperator
from kpflow.op_common import LinearOperator
from kpflow.pytree_shape import ShapeSpec


def choose_device(preferred: str = "auto") -> torch.device:
    """Choose CUDA when available, otherwise CPU."""
    if preferred != "auto":
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_pythia_checkpoint(
    model_name: str = "EleutherAI/pythia-14m",
    revision: str = "step0",
    device: str = "auto",
    dtype: torch.dtype = torch.float32,
    cache_dir: Optional[str] = None,
    cpu_fallback: bool = True,
):
    """Load tokenizer/model, retrying on CPU after a CUDA OOM if requested."""
    try:
        from transformers import AutoTokenizer, GPTNeoXForCausalLM
    except ImportError as error:
        raise ImportError(
            "Pythia support requires `pip install transformers huggingface_hub safetensors`."
        ) from error

    target = choose_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, cache_dir=cache_dir)
    model = GPTNeoXForCausalLM.from_pretrained(
        model_name, revision=revision, cache_dir=cache_dir, torch_dtype=dtype,
    )
    model.eval()
    model.requires_grad_(False)
    try:
        model.to(target)
    except torch.cuda.OutOfMemoryError:
        if target.type != "cuda" or not cpu_fallback:
            raise
        model.cpu()
        torch.cuda.empty_cache()
        gc.collect()
        target = torch.device("cpu")
    return tokenizer, model, target


def _detach_tree(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach()
    if isinstance(value, tuple):
        return tuple(_detach_tree(x) for x in value)
    if isinstance(value, list):
        return [_detach_tree(x) for x in value]
    if isinstance(value, dict):
        return {key: _detach_tree(x) for key, x in value.items()}
    return value


def _first_tensor(output: Any) -> torch.Tensor:
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
        return output[0]
    raise TypeError("A transformer layer must return a tensor or a tuple beginning with one")


@dataclass
class PythiaGreenContext:
    """Captured trajectory and exact Green operator for one teacher-forced batch."""

    model: torch.nn.Module
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    states: torch.Tensor
    logits: torch.Tensor
    green: LayerwiseGreenOperator
    layer_args: Tuple[Tuple[Any, ...], ...]
    layer_kwargs: Tuple[Dict[str, Any], ...]

    @property
    def constraint_jacobian(self):
        return self.green.constraint_jacobian()

    def parameter_jacobian(self, include_embedding: bool = True):
        """Return matrix-free ``D_theta F`` for the captured transformer graph."""
        return PythiaConstraintParameterJacobian(
            self, include_embedding=include_embedding
        )

    def parameter_gram(self, include_embedding: bool = True):
        """Return ``K = (D_theta F)(D_theta F)^*`` matrix-free."""
        return self.parameter_jacobian(include_embedding).gram()

    def gentk(self, include_embedding: bool = True):
        """Return the state-space GeNTK ``P K P^*`` matrix-free."""
        parameter_jacobian = self.parameter_jacobian(include_embedding)
        return self.green @ parameter_jacobian.gram() @ self.green.T

    def hidden_parameter_jacobian(self, include_embedding: bool = True):
        """Differentiate the explicit hidden trajectory directly with respect to theta.

        This operator is intentionally independent of the implicit
        factorization and is useful for validating
        ``D_theta h D_theta h^* = P K P^*``.
        """
        return PythiaHiddenParameterJacobian(
            self, include_embedding=include_embedding
        )

    def direct_hidden_ntk(self, include_embedding: bool = True):
        """Return the directly differentiated hidden-state NTK."""
        return self.hidden_parameter_jacobian(include_embedding).gram()


@dataclass
class PythiaStateBatch:
    """Raw residual-stream states shaped ``[depth, batch, token, hidden]``.

    Boundary zero is the embedding output entering block zero. Boundary
    ``l + 1`` is the raw output of transformer block ``l``; the final layer
    norm is deliberately not applied.
    """

    states: torch.Tensor
    logits: torch.Tensor
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    tokens: List[List[str]]

    @property
    def lengths(self) -> torch.Tensor:
        return self.attention_mask.sum(dim=-1)

    def for_prompt(self, index: int = 0, trim_padding: bool = True) -> torch.Tensor:
        """Return one trajectory as ``[depth, token, hidden]``."""
        state = self.states[:, index]
        return state[:, :int(self.lengths[index])] if trim_padding else state


def extract_pythia_states(
    model: torch.nn.Module,
    tokenizer,
    prompts: str | Sequence[str],
    *,
    device: Optional[torch.device] = None,
    max_length: int = 64,
) -> PythiaStateBatch:
    """Extract raw block-boundary states without constructing ``P`` or an NTK."""
    if not hasattr(model, "gpt_neox") or not hasattr(model.gpt_neox, "layers"):
        raise TypeError("Expected a Hugging Face GPTNeoXForCausalLM/Pythia model")
    prompts = [prompts] if isinstance(prompts, str) else list(prompts)
    if not prompts:
        raise ValueError("prompts must be nonempty")
    target = next(model.parameters()).device if device is None else torch.device(device)
    encoded = tokenize_prompts(tokenizer, prompts, target, max_length=max_length)
    layers = list(model.gpt_neox.layers)
    first_input: List[Optional[torch.Tensor]] = [None]
    outputs: List[Optional[torch.Tensor]] = [None] * len(layers)
    handles = []

    def first_pre_hook(module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        first_input[0] = hidden.detach()

    handles.append(layers[0].register_forward_pre_hook(first_pre_hook, with_kwargs=True))
    for index, layer in enumerate(layers):
        def post_hook(module, args, kwargs, output, index=index):
            outputs[index] = _first_tensor(output).detach()
        handles.append(layer.register_forward_hook(post_hook, with_kwargs=True))

    old_use_cache = getattr(model.config, "use_cache", False)
    try:
        model.config.use_cache = False
        with torch.no_grad():
            result = model(
                **encoded, use_cache=False, output_hidden_states=False,
                return_dict=True,
            )
    finally:
        model.config.use_cache = old_use_cache
        for handle in handles:
            handle.remove()
    if first_input[0] is None or any(value is None for value in outputs):
        raise RuntimeError("Failed to capture every GPT-NeoX block boundary")

    input_ids = encoded["input_ids"]
    return PythiaStateBatch(
        states=torch.stack([first_input[0], *outputs], dim=0),
        logits=result.logits.detach(),
        input_ids=input_ids,
        attention_mask=encoded["attention_mask"],
        tokens=[tokenizer.convert_ids_to_tokens(row) for row in input_ids],
    )


class PythiaConstraintParameterJacobian(LinearOperator):
    """Matrix-free parameter Jacobian of the captured depth constraints.

    With depth-boundary states ``h[0], ..., h[L]``, the constraints are
    ``F[0] = h[0] - embed_theta(tokens)`` and
    ``F[l+1] = h[l+1] - block_l(h[l]; theta_l)``.  Thus ``D_theta F`` is
    block diagonal over the embedding/block parameter groups.  JVPs and VJPs
    are evaluated one module at a time; no Jacobian or dense Gram is formed.

    The final layer norm and LM head are intentionally absent because they are
    an output/readout map, not parameters of this hidden-state constraint.
    """

    _vmap = False

    def __init__(self, context: PythiaGreenContext, include_embedding: bool = True):
        self.context = context
        self.include_embedding = bool(include_embedding)
        self.model = context.model
        self.embedding = self.model.gpt_neox.embed_in
        self.embedding_dropout = self.model.gpt_neox.emb_dropout
        self.modules = tuple(self.model.gpt_neox.layers)
        self.layer_primals = tuple(layer.primal for layer in context.green.layers)

        embedding_parameters = dict(self.embedding.named_parameters())
        layer_parameters = tuple(
            dict(module.named_parameters()) for module in self.modules
        )
        self.parameters = {
            "embedding": embedding_parameters if self.include_embedding else {},
            "layers": layer_parameters,
        }
        self.embedding_buffers = dict(self.embedding.named_buffers())
        self.layer_buffers = tuple(
            dict(module.named_buffers()) for module in self.modules
        )
        parameter_leaves, _ = torch.utils._pytree.tree_flatten(self.parameters)
        self.parameter_count = sum(parameter.numel() for parameter in parameter_leaves)

        super().__init__(
            ShapeSpec.from_tree(self.parameters),
            context.green.shape_out,
            dev=context.green.dev,
            self_adjoint=False,
        )

        if self.include_embedding:
            with torch.no_grad():
                replay = self._embedding_call(self.parameters["embedding"])
            error = (replay - context.states[0]).abs().max().item()
            if error > 5e-5:
                raise RuntimeError(
                    f"Embedding replay mismatch: max abs error {error:.3e}"
                )

    def _embedding_call(self, parameters):
        embedded = functional_call(
            self.embedding,
            (parameters, self.embedding_buffers),
            (self.context.input_ids,),
        )
        return self.embedding_dropout(embedded)

    def _layer_call(self, index, parameters, hidden=None):
        if hidden is None:
            hidden = self.layer_primals[index]
        output = functional_call(
            self.modules[index],
            (parameters, self.layer_buffers[index]),
            (hidden, *self.context.layer_args[index]),
            self.context.layer_kwargs[index],
        )
        return _first_tensor(output)

    @torch.no_grad()
    def _matvec(self, tangent):
        rows = []
        if self.include_embedding:
            _, image = torch.func.jvp(
                self._embedding_call,
                (self.parameters["embedding"],),
                (tangent["embedding"],),
            )
            rows.append(-image)
        else:
            rows.append(torch.zeros_like(self.context.states[0]))

        for index, (parameters, direction) in enumerate(
            zip(self.parameters["layers"], tangent["layers"])
        ):
            call = lambda active, index=index: self._layer_call(index, active)
            _, image = torch.func.jvp(call, (parameters,), (direction,))
            rows.append(-image)
        return torch.stack(rows, dim=0)

    @torch.no_grad()
    def _rmatvec(self, cotangent):
        if self.include_embedding:
            _, pullback = torch.func.vjp(
                self._embedding_call, self.parameters["embedding"]
            )
            embedding_gradient = pullback(-cotangent[0])[0]
        else:
            embedding_gradient = {}

        layer_gradients = []
        for index, parameters in enumerate(self.parameters["layers"]):
            call = lambda active, index=index: self._layer_call(index, active)
            _, pullback = torch.func.vjp(call, parameters)
            layer_gradients.append(pullback(-cotangent[index + 1])[0])
        return {
            "embedding": embedding_gradient,
            "layers": tuple(layer_gradients),
        }

    def __str__(self) -> str:
        groups = "embedding+blocks" if self.include_embedding else "blocks"
        return (
            f"D_thetaF[GPT-NeoX {groups}; depth={len(self.modules)}; "
            f"parameters={self.parameter_count:,}]"
        )


class PythiaHiddenParameterJacobian(LinearOperator):
    """Direct Jacobian of the explicit hidden trajectory with respect to theta.

    Unlike :class:`PythiaConstraintParameterJacobian`, this class reruns the
    embedding and transformer blocks sequentially as a function of their
    parameters.  It does not call the Green operator or use the implicit
    derivative identity, making its Gram an independent reference NTK.
    """

    _vmap = False

    def __init__(self, context: PythiaGreenContext, include_embedding: bool = True):
        self.context = context
        self.constraint_parameter_jacobian = PythiaConstraintParameterJacobian(
            context, include_embedding=include_embedding
        )
        self.parameters = self.constraint_parameter_jacobian.parameters
        self.parameter_count = self.constraint_parameter_jacobian.parameter_count
        self.include_embedding = bool(include_embedding)
        super().__init__(
            ShapeSpec.from_tree(self.parameters),
            context.green.shape_out,
            dev=context.green.dev,
            self_adjoint=False,
        )

        with torch.no_grad():
            replay = self._trajectory(self.parameters)
        error = (replay - context.states).abs().max().item()
        if error > 5e-5:
            raise RuntimeError(
                f"Explicit trajectory replay mismatch: max abs error {error:.3e}"
            )

    def _trajectory(self, parameters):
        local = self.constraint_parameter_jacobian
        if self.include_embedding:
            hidden = local._embedding_call(parameters["embedding"])
        else:
            hidden = self.context.states[0]
        states = [hidden]
        for index, layer_parameters in enumerate(parameters["layers"]):
            hidden = local._layer_call(index, layer_parameters, hidden=hidden)
            states.append(hidden)
        return torch.stack(states, dim=0)

    @torch.no_grad()
    def _matvec(self, tangent):
        _, image = torch.func.jvp(
            self._trajectory, (self.parameters,), (tangent,)
        )
        return image

    @torch.no_grad()
    def _rmatvec(self, cotangent):
        _, pullback = torch.func.vjp(self._trajectory, self.parameters)
        return pullback(cotangent)[0]

    def __str__(self) -> str:
        groups = "embedding+blocks" if self.include_embedding else "blocks"
        return (
            f"D_thetah[direct GPT-NeoX {groups}; "
            f"parameters={self.parameter_count:,}]"
        )


def capture_pythia_green(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> PythiaGreenContext:
    """Capture the exact GPT-NeoX layer trajectory and construct matrix-free P.

    Forward pre-hooks record the precise attention mask, position IDs, and
    other arguments supplied by the installed Transformers version.  Each
    linearized layer subsequently reuses those fixed arguments for JVP/VJP.
    """
    if not hasattr(model, "gpt_neox") or not hasattr(model.gpt_neox, "layers"):
        raise TypeError("Expected a Hugging Face GPTNeoXForCausalLM/Pythia model")

    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    attention_mask = attention_mask.to(device)
    layers = list(model.gpt_neox.layers)
    calls: List[Optional[Tuple[Tuple[Any, ...], Dict[str, Any]]]] = [None] * len(layers)
    inputs: List[Optional[torch.Tensor]] = [None] * len(layers)
    outputs: List[Optional[torch.Tensor]] = [None] * len(layers)
    handles = []

    for index, layer in enumerate(layers):
        def pre_hook(module, args, kwargs, index=index):
            if args:
                hidden, extra_args = args[0], args[1:]
                fixed_kwargs = dict(kwargs)
            else:
                fixed_kwargs = dict(kwargs)
                hidden = fixed_kwargs.pop("hidden_states")
                extra_args = ()
            inputs[index] = hidden.detach()
            calls[index] = (_detach_tree(extra_args), _detach_tree(fixed_kwargs))

        def post_hook(module, args, kwargs, output, index=index):
            outputs[index] = _first_tensor(output).detach()

        handles.append(layer.register_forward_pre_hook(pre_hook, with_kwargs=True))
        handles.append(layer.register_forward_hook(post_hook, with_kwargs=True))

    old_use_cache = getattr(model.config, "use_cache", False)
    try:
        model.config.use_cache = False
        with torch.no_grad():
            result = model(
                input_ids=input_ids, attention_mask=attention_mask,
                use_cache=False, output_hidden_states=False, return_dict=True,
            )
    finally:
        model.config.use_cache = old_use_cache
        for handle in handles:
            handle.remove()

    if any(item is None for item in calls + inputs + outputs):
        raise RuntimeError("Failed to capture every GPT-NeoX layer call")

    linearized = []
    for index, (layer, primal, output, call_record) in enumerate(
        zip(layers, inputs, outputs, calls)
    ):
        extra_args, fixed_kwargs = call_record

        def layer_call(hidden, layer=layer, extra_args=extra_args, fixed_kwargs=fixed_kwargs):
            return _first_tensor(layer(hidden, *extra_args, **fixed_kwargs))

        # Catch capture/API mismatches before building an operator around them.
        with torch.no_grad():
            replay = layer_call(primal)
        error = (replay - output).abs().max().item()
        if error > 5e-5:
            raise RuntimeError(f"Layer {index} replay mismatch: max abs error {error:.3e}")
        linearized.append(LinearizedLayer(layer_call, primal, name=f"gpt_neox.layers.{index}"))

    states = torch.stack([inputs[0], *outputs], dim=0)
    green = LayerwiseGreenOperator(linearized, final_state=outputs[-1])
    return PythiaGreenContext(
        model=model, input_ids=input_ids, attention_mask=attention_mask,
        states=states, logits=result.logits.detach(), green=green,
        layer_args=tuple(record[0] for record in calls),
        layer_kwargs=tuple(record[1] for record in calls),
    )


def tokenize_prompts(tokenizer, prompts: Sequence[str], device: torch.device, max_length: int = 64):
    """Tokenize a fixed teacher-forced prompt batch with a valid pad token."""
    prompts = list(prompts)
    if tokenizer.pad_token_id is None:
        # Some released Pythia revisions (notably 1B) ship a generic fast
        # tokenizer whose special-token metadata is empty even though the
        # existing vocabulary still contains Pythia's end-of-text token.
        if tokenizer.eos_token_id is None:
            end_of_text = "<|endoftext|>"
            end_of_text_id = tokenizer.convert_tokens_to_ids(end_of_text)
            if end_of_text_id is None or end_of_text_id < 0:
                raise ValueError(
                    "The Pythia tokenizer has neither a pad token nor the "
                    "existing <|endoftext|> token needed as a padding fallback."
                )
            tokenizer.eos_token = end_of_text
        tokenizer.pad_token = tokenizer.eos_token
    encoded = tokenizer(
        prompts, return_tensors="pt", padding=len(prompts) > 1, truncation=True,
        max_length=max_length,
    )
    # The generic tokenizer attached to some 1B revisions emits this field,
    # but GPT-NeoX has no token-type input.
    encoded.pop("token_type_ids", None)
    return {key: value.to(device) for key, value in encoded.items()}
