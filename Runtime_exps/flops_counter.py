
from __future__ import annotations

import math
from collections import defaultdict, deque

import tensorflow as tf
from tensorflow.python.framework import convert_to_constants


# TensorFlow ops that are pure data movement (or control flow) -> 0 FLOPs.
_ZERO_OPS = {
    "Reshape", "Transpose", "Pack", "Unpack", "Split", "SplitV",
    "StridedSlice", "Pad", "Cast", "Identity", "IdentityN", "Const",
    "Placeholder", "NoOp", "Shape", "Size", "Rank", "Fill", "Tile",
    "BroadcastTo", "ExpandDims", "Squeeze", "StopGradient", "PreventGradient",
    "Range", "ConcatV2", "Concat", "Gather", "GatherV2", "Slice", "Stack",
    "Unstack", "Snapshot", "ZerosLike", "OnesLike", "Where", "Select",
    "Sum", "Mean", "Prod", "Max", "Min", "ArgMax", "ArgMin", "Any", "All",
    "TensorListFromTensor", "TensorListGetItem", "TensorListSetItem",
    "TensorListReserve", "TensorListStack", "TensorListLength",
    "TensorListConcatenate", "TensorListPushBack", "TensorListSplit",
    "TensorListGather", "ReadVariableOp", "VarHandleOp", "AssignVariableOp",
    "ResourceGather", "ResourceScatterUpdate", "IteratorGetNext",
    "PartitionedCall", "StatefulPartitionedCall", "Enter", "Exit", "Merge",
    "Switch", "NextIteration", "LoopCond", "Greater", "GreaterEqual", "Less",
    "LessEqual", "LogicalAnd", "LogicalOr", "LogicalNot", "NotEqual", "Equal",
    "GreaterEqual", "LessEqual", "FloorMod", "FloorDiv", "TruncateDiv",
    "Mod", "BitwiseAnd", "BitwiseOr", "BitwiseXor", "Invert", "IsFinite",
    "IsNan", "IsInf", "Fill", "BroadcastTo", "ExpandDims", "Squeeze",
}

# Elementwise / activation ops counted as `#output-elements` FLOPs each.
_ELEMENTWISE_OPS = {
    "BiasAdd", "Add", "AddV2", "AddN", "Sub", "Mul", "MulNoNan", "RealDiv",
    "Div", "Maximum", "Minimum", "SquaredDifference", "Rsqrt", "Sqrt",
    "Square", "Neg", "Abs", "Sign", "Floor", "Ceil", "Round", "Exp", "Log",
    "Log1p", "Expm1", "Sigmoid", "Tanh", "Softplus", "Softsign", "Erf",
    "Relu", "Relu6", "LeakyRelu", "Elu", "Selu", "Gelu", "Silu", "ClipByValue",
    "Pow", "Sigmoid", "Tanh", "Softmax", "SoftmaxV2", "LogSoftmax", "Erfc",
    "Einsum",
}

_FFT_OPS = {"RFFT", "FFT", "IFFT", "IRFFT", "FFT2D", "RFFT2D", "IFFT2D",
            "IRFFT2D", "IRFFT3D", "RFFT3D", "FFT3D", "IFFT3D"}


def _prod(dims):
    p = 1
    for d in dims:
        p *= d
    return p


def _shape_of_tensor(t):
    """Static shape of a Tensor as a list of ints (``-1`` = unknown rank/len
    dim), or None for a scalar / shape-less tensor."""
    if t is None:
        return None
    try:
        raw = t.shape.as_list()
    except (AttributeError, ValueError):
        return None
    if raw is None or not raw:
        return None
    out = []
    for x in raw:
        out.append(int(x) if x is not None else -1)
    return out


def _fill_batch(shape, batch_size):
    """Resolve a shape for FLOP counting: substitute the declared batch_size
    for a dynamic leading (batch) dim, and return None if any *non*-leading dim
    is still unknown (cannot count faithfully)."""
    if shape is None:
        return None
    out = list(shape)
    for i in range(len(out)):
        if out[i] < 0:
            if i == 0:
                out[i] = batch_size
            else:
                return None
    return out


def _einsum_flops(equation, in_shapes):
    """FLOPs of an Einsum = 2 * product over the sizes of the distinct index
    labels (every scalar multiply-add is indexed by exactly one assignment of
    all labels). Overlapping labels are counted once."""
    if "->" in equation:
        lhs, _ = equation.split("->")
    else:
        lhs = equation
    operands = lhs.split(",")
    label_size = {}
    for i, operand in enumerate(operands):
        if operand in ("...", "..") or i >= len(in_shapes) or not in_shapes[i]:
            continue
        for j, label in enumerate(operand):
            if label == "." or j >= len(in_shapes[i]):
                continue
            label_size[label] = in_shapes[i][j]
    total = 1
    for label in label_size:
        total *= label_size[label]
    return 2 * total


def _matmul_flops(in_shapes, batch_size):
    a = _fill_batch(in_shapes[0], batch_size)
    b = _fill_batch(in_shapes[1], batch_size) if len(in_shapes) > 1 else None
    if not a and not b:
        return 0.0
    # A (M,K) x B (K,N) -> (M,N). Inside a recurrent while-loop the activation
    # operand often loses its static shape while the kernel (a ReadVariableOp)
    # stays ``[K, N]``; recover M from the declared batch in that case.
    if len(in_shapes) >= 2 and a is None and b is not None and len(b) >= 2:
        # activation (batch, K) @ kernel (K, N)
        return 2.0 * batch_size * b[0] * b[1]
    if len(in_shapes) >= 2 and b is None and a is not None and len(a) >= 2:
        # kernel (M, K) @ activation (K, batch)  [unusual; weight on the left]
        return 2.0 * a[0] * a[1] * batch_size
    if not a or not b:
        return 0.0
    k = a[-1]
    batch = _prod(a[:-2])
    return 2.0 * batch * a[-2] * b[-1] * k


def _batch_matmul_flops(op, in_shapes, batch_size):
    # BatchMatMul[batch + [m,k]] x [batch + [k,n]] — the batch dims are SHARED
    # by both operands (they broadcast batch-wise), so count them once.
    # Respect adj_x / adj_y: attention score matmuls are x @ y^T (adj_y=True).
    a = _fill_batch(in_shapes[0], batch_size)
    b = _fill_batch(in_shapes[1], batch_size) if len(in_shapes) > 1 else None
    if not a or not b:
        return 0.0
    if len(a) < 3 or len(b) < 3:
        return 0.0
    try:
        adj_x = bool(op.get_attr("adj_x"))
    except ValueError:
        adj_x = False
    try:
        adj_y = bool(op.get_attr("adj_y"))
    except ValueError:
        adj_y = False
    # Effective (M, K) for a, (K, N) for b under optional transposition.
    m = a[-2] if not adj_x else a[-1]
    k_a = a[-1] if not adj_x else a[-2]
    k_b = b[-2] if not adj_y else b[-1]
    n = b[-1] if not adj_y else b[-2]
    # k_a and k_b must agree; prefer the one that is known (dynamic -> -1 filled).
    k = k_a if k_a == k_b else (k_a if k_b <= 0 else k_b)
    if k <= 0:
        return 0.0
    batch = _prod(a[:-2])
    return 2.0 * batch * m * n * k


def _conv2d_flops(in_shapes, batch_size):
    # NHWC: x[B,oh,ow,cin], w[kh,kw,cin,cout]
    x = _fill_batch(in_shapes[0], batch_size)
    w = _fill_batch(in_shapes[1], batch_size) if len(in_shapes) > 1 else None
    if not x or not w or len(x) < 4 or len(w) < 4:
        return 0.0
    kh, kw, cin, cout = w
    b, oh, ow = x[0], x[1], x[2]
    return 2.0 * b * oh * ow * cout * kh * kw * cin


def _depthwise_conv2d_flops(in_shapes, batch_size):
    # w[kh,kw,cin,channel_multiplier], no cross-channel mixing.
    x = _fill_batch(in_shapes[0], batch_size)
    w = _fill_batch(in_shapes[1], batch_size) if len(in_shapes) > 1 else None
    if not x or not w or len(x) < 4 or len(w) < 4:
        return 0.0
    kh, kw, cin, multiplier = w
    b, oh, ow = x[0], x[1], x[2]
    return 2.0 * b * oh * ow * cin * kh * kw * multiplier


def _fft_flops(out_shape, in_shapes, batch_size):
    """~5 * n * log2(n) flops per 1-D transform, times the number of parallel
    transforms (product of the remaining dims)."""
    target = None
    for s in (out_shape, in_shapes[0]):
        s = _fill_batch(s, batch_size)
        if s:
            target = s
            break
    if not target:
        return 0.0
    n = target[-1]
    other = _prod(target[:-1])
    return 5.0 * n * math.log2(max(2, n)) * other


def _op_flops(op, batch_size):
    op_type = op.type
    in_shapes = [_shape_of_tensor(t) for t in op.inputs]
    out_t = op.outputs[0] if op.outputs else None
    out_shape = _shape_of_tensor(out_t)

    if op_type == "MatMul":
        return _matmul_flops(in_shapes, batch_size)
    if op_type in ("BatchMatMul", "BatchMatMulV2", "BatchMatMulV3"):
        return _batch_matmul_flops(op, in_shapes, batch_size)
    if op_type == "Einsum":
        eq = op.get_attr("equation")
        eq = eq.decode() if isinstance(eq, bytes) else eq
        filled = [_fill_batch(s, batch_size) for s in in_shapes]
        return float(_einsum_flops(eq, filled))
    if op_type == "Conv2D":
        return _conv2d_flops(in_shapes, batch_size)
    if op_type == "DepthwiseConv2dNative":
        return _depthwise_conv2d_flops(in_shapes, batch_size)
    if op_type in _FFT_OPS:
        return _fft_flops(out_shape, in_shapes, batch_size)
    if op_type in _ELEMENTWISE_OPS:
        s = _fill_batch(out_shape or in_shapes[0], batch_size) if (
            out_shape or (in_shapes and in_shapes[0])) else None
        return float(_prod(s)) if s else 0.0
    if op_type in _ZERO_OPS:
        return 0.0
    # Unknown op type: count as output elements (best effort).
    s = _fill_batch(out_shape, batch_size) if out_shape else None
    return float(_prod(s)) if s else 0.0


def _loop_analysis(ops):
    """Return (has_loop, in_loop_set). ``in_loop_set`` holds the loop-body ops."""
    adj = defaultdict(list)
    rev = defaultdict(list)
    for op in ops:
        for t in op.inputs:
            if t.op is not None:
                adj[t.op].append(op)
                rev[op].append(t.op)
        for c in op.control_inputs:
            adj[c].append(op)
            rev[op].append(c)

    merges = [o for o in ops if o.type == "Merge"]
    has_loop = bool(merges)

    # Forward reachability from Merge (loop-carried values) ...
    fwd = set()
    dq = deque(merges)
    while dq:
        cur = dq.popleft()
        for nxt in adj[cur]:
            if nxt not in fwd:
                fwd.add(nxt)
                dq.append(nxt)

    # Backward reachability to NextIteration / Exit (loop-carried outputs) ...
    bwd = set()
    dq = deque([o for o in ops if o.type in ("NextIteration", "Exit")])
    while dq:
        cur = dq.popleft()
        for prv in rev[cur]:
            if prv not in bwd:
                bwd.add(prv)
                dq.append(prv)

    def in_loop(op):
        if op.type in ("Merge", "Enter", "Exit", "NextIteration", "Switch",
                       "LoopCond", "Const", "Placeholder", "NoOp", "Identity"):
            return False
        return op in fwd and op in bwd

    in_loop_set = {o for o in ops if in_loop(o)}
    return has_loop, in_loop_set


def _spans_time(op, seq_len):
    """True if an op already operates over the full time axis rather than per
    timestep, so it must NOT be multiplied by ``seq_len``.

    We key on the op's *output* leading dim (the "batch/M" axis: M for a MatMul,
    B for a conv, the elementwise row dim): a genuine RNN/scan per-timestep op
    has output leading dim == batch_size (1 here), while a loop that vectorizes
    over the whole sequence (e.g. keras_nac readouts) emits tensors whose leading
    dim is a multiple of ``seq_len``. We deliberately ignore input/weight shapes
    (a kernel's first dim = feature width, unrelated to time). Dynamic (unknown)
    output shapes default to per-timestep so they stay scaled."""
    if not op.outputs:
        return False
    shape = op.outputs[0].shape
    if shape is None or shape.rank is None or shape.rank == 0:
        return False
    dims = shape.as_list()
    if not dims or dims[0] is None:
        return False
    return bool(dims[0] >= seq_len)


def get_flops(model, batch_size=1, seq_len=1024, input_dim=64):
    """Count FLOPs (MAC pairs x2) of ``model`` on a (batch, seq_len, input_dim)
    input, faithfully accounting for recurrent while-loops (x seq_len)."""
    input_spec = tf.TensorSpec(shape=(batch_size, seq_len, input_dim),
                               dtype=tf.float32)
    concrete = tf.function(model).get_concrete_function(input_spec)
    frozen = convert_to_constants.convert_variables_to_constants_v2(concrete)
    ops = frozen.graph.get_operations()

    has_loop, in_loop_set = _loop_analysis(ops)

    loop_flops = 0.0
    outside_flops = 0.0
    for op in ops:
        f = _op_flops(op, batch_size)
        if has_loop and op in in_loop_set and not _spans_time(op, seq_len):
            loop_flops += f
        else:
            outside_flops += f

    total = loop_flops * seq_len + outside_flops if has_loop else outside_flops
    return int(round(total))
