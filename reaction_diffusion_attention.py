import tensorflow as tf

@tf.keras.utils.register_keras_serializable(package="keras-nac", name="RDA")
class RDA(tf.keras.layers.Layer):
    '''
    Reaction-Diffusion Attention (RDA)
    =========================================

    RDA is a new class of CT-Attention that utilizes Reaction-Diffusion 
    Partial Differential Equation to calculate attention score. 
    '''

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        topk: int = 8,
        euler_steps: int = 20,
        activation=None,
        delta_t: float = 1.0,
        mass_mode: str = "irregular",
        use_riemann_sum: bool = False,
        use_diffusion: bool = True,
        return_attention: bool = False,
        return_sequences: bool = False,
        use_pairwise: bool = False,
        dropout: float = 0.0,
        use_bias: bool = True,
        tau_epsilon: float = 1e-6,
        diffusion_strength: float = 1.0,
        temporal_decay: float = 1.0,
        step_epsilon: float = 1e-12,
        **kwargs,
    ):
        '''
        Args:
            d_model: model width; divisible by num_heads.
            num_heads: number of attention heads.
            topk: keys selected per query.
            euler_steps: number of Euler iterations.
            activation: activation after the output projection.
            delta_t: Euler step size.
            mass_mode: "regular" (unit masses) or "irregular" (from gaps).
            use_riemann_sum: scale the output by the effective step dt.
            use_diffusion: include the diffusion term.
            return_attention: also return the attention weights.
            return_sequences: return [B, T, d_model] instead of [B, d_model].
            use_pairwise: attend to all keys instead of top-k.
            dropout: dropout on the attention weights.
            use_bias: use biases in the projections and gates.
            tau_epsilon: stabiliser added to the reaction rate.
            diffusion_strength: multiplier on the conductances.
            temporal_decay: conductance decay scale; 0 disables decay.
            step_epsilon: stabiliser in the stability bound.
        '''
        super().__init__(**kwargs)
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if mass_mode not in ("regular", "irregular"):
            raise ValueError("mass_mode must be 'regular' or 'irregular'")

        self.d_model = d_model
        self.num_heads = num_heads
        self.depth = d_model // num_heads
        self.topk = int(topk)
        self.euler_steps = int(euler_steps)
        self.delta_t = float(delta_t)
        self.tau_epsilon = float(tau_epsilon)
        self.dropout = float(dropout)
        self.activation = tf.keras.activations.get(activation)
        self.use_bias = bool(use_bias)
        self.use_pairwise = bool(use_pairwise)
        self.return_attention = bool(return_attention)
        self.return_sequences = bool(return_sequences)
        self.use_diffusion = bool(use_diffusion)
        self.use_riemann_sum = bool(use_riemann_sum)
        self.diffusion_strength = float(diffusion_strength)
        self.mass_mode = mass_mode
        self.temporal_decay = float(temporal_decay)
        self.step_epsilon = float(step_epsilon)

        self.supports_masking = True

        self.q_dense = tf.keras.layers.Dense(d_model, use_bias=self.use_bias, name="q_proj")
        self.k_dense = tf.keras.layers.Dense(d_model, use_bias=self.use_bias, name="k_proj")
        self.v_dense = tf.keras.layers.Dense(d_model, use_bias=self.use_bias, name="v_proj")
        self.out_dense = tf.keras.layers.Dense(d_model, use_bias=self.use_bias, name="out_proj")

        self.gate_in = tf.keras.layers.Dense(d_model, use_bias=self.use_bias, name="gate_in")
        self.gate_out = tf.keras.layers.Dense(3, use_bias=self.use_bias, name="gate_out")

        if self.use_diffusion:
            self.cond_scale = self.add_weight(
                name="cond_scale",
                shape=(1,),
                trainable=True,
                initializer=tf.keras.initializers.Ones(),
                constraint=tf.keras.constraints.NonNeg(),
            )

        self.attn_dropout = tf.keras.layers.Dropout(self.dropout)

    def split_heads(self, x):
        """[B, T, d_model] -> [B, H, T, depth]."""
        B, T = tf.shape(x)[0], tf.shape(x)[1]
        x = tf.reshape(x, (B, T, self.num_heads, self.depth))
        return tf.transpose(x, perm=[0, 2, 1, 3])

    def combine_heads(self, x):
        """[B, H, T, depth] -> [B, T, d_model]."""
        x = tf.transpose(x, perm=[0, 2, 1, 3])
        B, T = tf.shape(x)[0], tf.shape(x)[1]
        return tf.reshape(x, (B, T, self.d_model))

    def sparse_topk_pairwise(self, q, k, K=None, beam=None):
        """Subquadratic sparse top-k using hierarchical beam search

        Args:
            q: [B, H, Tq, D]
            k: [B, H, Tk, D]
            K: number of keys selected per query
            beam: beam width (default: max(K, 32))

        Returns:
            keys: [B, H, Tq, K, D]
            idx:  [B, H, Tq, K]

        Complexity:
            Time:  O(n * log(n) * D)
            Space: O(n * D)
        """
        if K is None:
            K = self.topk

        if k.shape[2] is None:  # dynamic key length: exact top-K
            Tk = tf.shape(k)[2]
            k_num = tf.minimum(tf.cast(K, tf.int32), Tk)
            scores = tf.einsum("bhqd,bhkd->bhqk", q, k)
            idx = tf.math.top_k(scores, k=k_num, sorted=True).indices
            keys = tf.gather(k, idx, axis=2, batch_dims=2)
            return keys, idx

        Tk = int(k.shape[2])
        K = min(int(K), Tk)
        if K < 1:
            raise ValueError("K must be >= 1.")

        beam = max(K, 8) if beam is None else max(K, beam)
        beam = min(beam, Tk)
        k_num = min(K, beam)

        if Tk <= 2 * beam:  # short sequences: exact top-K
            scores = tf.einsum("bhqd,bhkd->bhqk", q, k)
            idx = tf.math.top_k(scores, k=k_num, sorted=True).indices
            keys = tf.gather(k, idx, axis=2, batch_dims=2)
            return keys, idx

        # Beam search down an average-pooled key pyramid.
        levels = [k]
        while levels[-1].shape[2] > 1:
            x = levels[-1]
            if x.shape[2] % 2:
                x = tf.concat([x, x[:, :, -1:, :]], axis=2)
            levels.append(0.5 * (x[:, :, 0::2, :] + x[:, :, 1::2, :]))

        B, H, Tq = tf.shape(q)[0], tf.shape(q)[1], tf.shape(q)[2]
        ids = tf.zeros(tf.stack([B, H, Tq, 1]), dtype=tf.int32)
        qe = q[..., tf.newaxis, :]

        for level in range(len(levels) - 1, 0, -1):
            n = levels[level - 1].shape[2]
            children = tf.stack([2 * ids, 2 * ids + 1], axis=-1)
            children = tf.reshape(
                children, tf.concat([tf.shape(ids)[:3], [-1]], axis=0))

            pooled = tf.gather(
                levels[level - 1], tf.minimum(children, n - 1),
                axis=2, batch_dims=2)
            scores = tf.reduce_sum(qe * pooled, axis=-1)
            scores = tf.where(children < n, scores,
                              tf.cast(-1e30, scores.dtype))

            width = tf.minimum(tf.constant(beam, tf.int32),
                               tf.shape(children)[-1])
            _, pick = tf.math.top_k(scores, k=width, sorted=True)
            ids = tf.minimum(
                tf.gather(children, pick, axis=3, batch_dims=3), n - 1)

        idx = ids[..., :k_num]
        keys = tf.gather(k, idx, axis=2, batch_dims=2)
        return keys, idx

    def _build_gates(self):
        # Gate kernels are applied manually, so build them explicitly.
        if not self.gate_in.built:
            self.gate_in.build(tf.TensorShape([None, 2 * self.depth]))
        if not self.gate_out.built:
            self.gate_out.build(tf.TensorShape([None, self.d_model]))

    def _compute_gates(self, q, k, topk_idx=None):
        """Predict per-node (rate, source, diffusivity).

        gate_in and gate_out are linear, so they fold into one affine pair
        scorer raw(q, k) = q @ Wq2 + k @ Wk2 + b, evaluated per query and
        per key and gathered at the selected indices.

        Returns: lam, source, diffusion.
        """
        self._build_gates()

        # Pin to float32 (kernels may arrive fp16 under mixed precision).
        W1 = tf.cast(tf.convert_to_tensor(self.gate_in.kernel), tf.float32)
        W2 = tf.cast(tf.convert_to_tensor(self.gate_out.kernel), tf.float32)
        D = self.depth
        Wq2 = tf.matmul(W1[:D], W2)
        Wk2 = tf.matmul(W1[D:], W2)

        qa = tf.tensordot(tf.cast(q, tf.float32), Wq2, axes=[[-1], [0]])
        ka = tf.tensordot(tf.cast(k, tf.float32), Wk2, axes=[[-1], [0]])

        if topk_idx is not None:
            ka = tf.gather(ka, topk_idx, axis=2, batch_dims=2)
            raw = qa[..., tf.newaxis, :] + ka               # [B, H, Tq, K, 3]
        else:
            raw = qa[..., tf.newaxis, :] + ka[:, :, tf.newaxis, :, :]

        bias = None
        if self.gate_in.bias is not None:
            b1 = tf.cast(tf.convert_to_tensor(self.gate_in.bias), tf.float32)
            bias = tf.matmul(b1[tf.newaxis, :], W2)
        if self.gate_out.bias is not None:
            b2 = tf.cast(tf.convert_to_tensor(self.gate_out.bias), tf.float32)[tf.newaxis, :]
            bias = b2 if bias is None else bias + b2
        if bias is not None:
            raw = raw + bias

        lam = tf.nn.softplus(raw[..., 0]) + self.tau_epsilon
        source = tf.nn.tanh(raw[..., 1])
        diffusion = tf.nn.relu(raw[..., 2])
        return lam, source, diffusion

    def _timestamp_features(self, timestamps, topk_idx):
        """Nodal masses [B, H, Tq, K] and pairwise distances [B, H, Tq, K, K].

        Either may be None (regular mass mode / no temporal decay).
        """
        t = tf.cast(timestamps, tf.float32)
        if t.shape.rank == 3:
            t = tf.squeeze(t, axis=-1)

        mass, pair_delta_t = None, None
        if self.mass_mode == "irregular":
            # mu_j = 1 + log1p(relu(t_j - t_{j-1})); first gap is 1.
            gaps = tf.concat(
                [tf.ones_like(t[:, :1]), tf.nn.relu(t[:, 1:] - t[:, :-1])],
                axis=1)
            m = 1.0 + tf.math.log1p(gaps)
            if topk_idx is None:
                mass = m[:, tf.newaxis, tf.newaxis, :]
            else:
                mass = tf.gather(m, topk_idx, batch_dims=1, axis=1)
        if self.use_diffusion and self.temporal_decay > 0.0:
            if topk_idx is None:
                t_sel = t[:, tf.newaxis, tf.newaxis, :]
            else:
                t_sel = tf.gather(t, topk_idx, batch_dims=1, axis=1)
            pair_delta_t = (
                tf.abs(t_sel[..., :, tf.newaxis] - t_sel[..., tf.newaxis, :])
                / self.temporal_decay)
        return mass, pair_delta_t

    def _solve_field(self, mass, lam, source, diffusion=None,
                    node_valid=None, pair_delta_t=None):
        """Integrate the field with explicit Euler.

        With zero diagonal, C = s g g^T is rank one, so
        (L a)_i = s g_i (S a_i - g.a) with diag(L)_i = s g_i (S - g_i) and
        S = sum(g): each step is O(K) with no K x K tensor. The dense
        Laplacian path is only needed for temporal decay.
        Returns (a [B, H, Tq, K], dt scalar).
        """
        lam = tf.cast(lam, tf.float32)
        source = tf.cast(source, tf.float32)
        mass = tf.constant(1.0, tf.float32) if mass is None else tf.cast(mass, tf.float32)
        dt_max = tf.constant(self.delta_t, tf.float32)

        if not self.use_diffusion:
            # No diffusion: pure reaction ODE.
            dt = tf.minimum(dt_max, tf.reduce_min(
                mass / (mass * lam + self.step_epsilon)))
            a = tf.zeros_like(lam)
            for _ in range(self.euler_steps):
                a = a + dt * (source - lam * a)
            return a, dt

        g = tf.cast(diffusion, tf.float32)
        if node_valid is not None:
            # Zero conductances at masked nodes.
            g = g * tf.cast(node_valid, tf.float32)
        s = self.diffusion_strength * tf.cast(self.cond_scale, tf.float32)

        if pair_delta_t is None:
            S = tf.reduce_sum(g, axis=-1, keepdims=True)
            deg = s * g * (S - g)                       # diag(L)
            dt = tf.minimum(dt_max, tf.reduce_min(
                mass / (deg + mass * lam + self.step_epsilon)))

            a = tf.zeros_like(g)
            for _ in range(self.euler_steps):
                ga = tf.reduce_sum(g * a, axis=-1, keepdims=True)
                lap = s * g * (S * a - ga)              # L @ a
                a = a + dt * (source - lam * a) - dt * (lap / mass)
            return a, dt

        c = s * g[..., :, tf.newaxis] * g[..., tf.newaxis, :]
        c = c * tf.exp(-tf.cast(pair_delta_t, tf.float32))
        c = tf.linalg.set_diag(c, tf.zeros_like(tf.linalg.diag_part(c)))
        deg = tf.reduce_sum(c, axis=-1)                 # diag(L)
        dt = tf.minimum(dt_max, tf.reduce_min(
            mass / (deg + mass * lam + self.step_epsilon)))

        a = tf.zeros_like(g)
        for _ in range(self.euler_steps):
            lap = deg * a - tf.linalg.matvec(c, a)      # L @ a
            a = a + dt * (source - lam * a) - dt * (lap / mass)
        return a, dt

    def call(self, inputs, mask=None, training=None, timestamps=None):
        """ Forward pass
        Args:
            inputs: [B, T, d_model], (query, key, value), or (query, memory).
            mask: key mask [Tk]/[B, Tk] or pair mask [B, Tq, Tk]; applied
                after selection, so masked nodes get zero attention.
            timestamps: [B, T] observation times of the keys.
            training: dropout flag.

        Returns:
            The output, and the attention weights if return_attention=True.
        """
        if isinstance(mask, (list, tuple)):
            mask = mask[0] if len(mask) > 0 else None
            if mask is None or (hasattr(mask, "shape") and mask.shape == ()):
                mask = None

        if isinstance(inputs, (list, tuple)):
            if len(inputs) == 3:
                q_in, k_in, v_in = inputs
            elif len(inputs) == 2:
                # (query, memory): key = value = memory.
                q_in, v_in = inputs
                k_in = v_in
            else:
                raise ValueError(
                    "inputs must be a single tensor or a (query, key, value) "
                    "tuple, or a (query, memory) tuple")
        else:
            q_in = k_in = v_in = inputs

        qh = self.split_heads(self.q_dense(q_in))
        kh = self.split_heads(self.k_dense(k_in))
        vh = self.split_heads(self.v_dense(v_in))

        qf = tf.cast(qh, tf.float32)
        kf = tf.cast(kh, tf.float32)
        topk_idx = None
        if self.use_pairwise:
            v_sel = vh
        else:
            _, topk_idx = self.sparse_topk_pairwise(qf, kf, self.topk)
            v_sel = tf.gather(vh, topk_idx, batch_dims=2, axis=2)

        lam, source, diffusion = self._compute_gates(qf, kf, topk_idx)

        mass, pair_delta_t = None, None
        if timestamps is not None:
            mass, pair_delta_t = self._timestamp_features(timestamps, topk_idx)

        node_valid = None
        if mask is not None:
            key_mask = tf.cast(mask, tf.float32)
            rank = key_mask.shape.rank
            if rank not in (1, 2, 3):
                raise ValueError(f"Unsupported mask rank {rank}")
            if topk_idx is None:  # pairwise: broadcast, no [B, H, Tq, Tk] copy
                if rank == 1:
                    node_valid = key_mask[tf.newaxis, tf.newaxis, tf.newaxis, :]
                elif rank == 2:
                    node_valid = key_mask[:, tf.newaxis, tf.newaxis, :]
                else:
                    node_valid = key_mask[:, tf.newaxis, :, :]
            elif rank == 1:
                node_valid = tf.gather(key_mask, topk_idx, axis=0)
            elif rank == 2:
                node_valid = tf.gather(key_mask, topk_idx,
                                       batch_dims=1, axis=1)
            else:
                # Transpose indices so (B, Tq) form the gather batch.
                idx_t = tf.transpose(topk_idx, [0, 2, 1, 3])    # [B, Tq, H, K]
                nv = tf.gather(key_mask, idx_t, batch_dims=2, axis=2)
                node_valid = tf.transpose(nv, [0, 2, 1, 3])     # [B, H, Tq, K]

        a, dt = self._solve_field(mass, lam, source,
                                 diffusion=diffusion,
                                 node_valid=node_valid,
                                 pair_delta_t=pair_delta_t)

        if node_valid is not None:
            valid = tf.cast(node_valid > 0, tf.bool)
            logits = tf.where(valid, a, tf.constant(-1e9, tf.float32))
            attn_weights = tf.nn.softmax(logits, axis=-1)
            any_valid = tf.reduce_any(valid, axis=-1, keepdims=True)
            attn_weights = tf.where(any_valid, attn_weights,
                                    tf.zeros_like(attn_weights))
        else:
            attn_weights = tf.nn.softmax(a, axis=-1)

        attn_weights = self.attn_dropout(attn_weights, training=training)

        aw = tf.cast(attn_weights, vh.dtype)
        if self.use_pairwise:
            output = tf.einsum("bhqk,bhkd->bhqd", aw, vh)
        else:
            output = tf.einsum("bhqk,bhqkd->bhqd", aw, v_sel)
        if self.use_riemann_sum:
            output = output * tf.cast(dt, vh.dtype)

        out = self.out_dense(self.combine_heads(output))
        if self.activation is not None:
            out = self.activation(out)
        if not self.return_sequences:
            out = out[:, -1, :]
        if self.return_attention:
            return out, attn_weights
        return out

    def compute_mask(self, inputs, previous_mask=None):
        if not isinstance(inputs, (list, tuple)):
            return previous_mask
        if isinstance(previous_mask, (list, tuple)):
            return previous_mask[0]
        return None

    def get_config(self):
        config = super().get_config()
        config.update({
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "topk": self.topk,
            "euler_steps": self.euler_steps,
            "activation": tf.keras.activations.serialize(self.activation),
            "delta_t": self.delta_t,
            "mass_mode": self.mass_mode,
            "use_riemann_sum": self.use_riemann_sum,
            "use_diffusion": self.use_diffusion,
            "return_attention": self.return_attention,
            "return_sequences": self.return_sequences,
            "use_pairwise": self.use_pairwise,
            "dropout": self.dropout,
            "use_bias": self.use_bias,
            "tau_epsilon": self.tau_epsilon,
            "diffusion_strength": self.diffusion_strength,
            "temporal_decay": self.temporal_decay,
            "step_epsilon": self.step_epsilon,
        })
        return config
