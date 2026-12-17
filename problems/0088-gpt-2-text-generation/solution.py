import numpy as np


def load_encoder_hparams_and_params(model_size: str = "124M", models_dir: str = "models"):
    class DummyBPE:
        def __init__(self):
            self.encoder_dict = {"hello": 1, "world": 2, "<UNK>": 0}

        def encode(self, text: str):
            tokens = text.strip().split()
            return [self.encoder_dict.get(token, self.encoder_dict["<UNK>"]) for token in tokens]

        def decode(self, token_ids: list):
            reversed_dict = {v: k for k, v in self.encoder_dict.items()}
            return " ".join([reversed_dict.get(tok_id, "<UNK>") for tok_id in token_ids])

    hparams = {
        "n_ctx": 1024,
        "n_head": 2,
    }

    params = {
        "wte": np.random.rand(3, 10),
        "wpe": np.random.rand(1024, 10),
        "blocks": [{
            "mlp": {
                "c_fc": {"w": np.random.rand(10, 20), "b": np.random.rand(20)},
                "c_proj": {"w": np.random.rand(20, 10), "b": np.random.rand(10)},
            },
            "attn": {
                "c_attn": {"w": np.random.rand(10, 30), "b": np.random.rand(30)},
                "c_proj": {"w": np.random.rand(10, 10), "b": np.random.rand(10)},
            },
            "ln_1": {"g": np.ones(10), "b": np.zeros(10)},
            "ln_2": {"g": np.ones(10), "b": np.zeros(10)},
        }],
        "ln_f": {
            "g": np.ones(10),
            "b": np.zeros(10),
        },
    }

    return DummyBPE(), hparams, params


def linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    return x @ w + b


def layernorm(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return g * (x - mean) / np.sqrt(var + eps) + b


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def mha(x: np.ndarray, attn: dict, n_head: int) -> np.ndarray:
    seq_len, d_model = x.shape
    d_head = d_model // n_head

    qkv = linear(x, attn["c_attn"]["w"], attn["c_attn"]["b"])
    q, k, v = np.split(qkv, 3, axis=-1)

    q_heads = q.reshape(seq_len, n_head, d_head).transpose(1, 0, 2)
    k_heads = k.reshape(seq_len, n_head, d_head).transpose(1, 0, 2)
    v_heads = v.reshape(seq_len, n_head, d_head).transpose(1, 0, 2)

    causal_mask = np.triu(np.full((seq_len, seq_len), -1e10), k=1)
    scores = (q_heads @ k_heads.transpose(0, 2, 1)) / np.sqrt(d_head) + causal_mask
    attn_probs = softmax(scores, axis=-1)

    context = (attn_probs @ v_heads).transpose(1, 0, 2).reshape(seq_len, d_model)
    return linear(context, attn["c_proj"]["w"], attn["c_proj"]["b"])


def ffn(x: np.ndarray, mlp: dict) -> np.ndarray:
    hidden = gelu(linear(x, mlp["c_fc"]["w"], mlp["c_fc"]["b"]))
    return linear(hidden, mlp["c_proj"]["w"], mlp["c_proj"]["b"])


def gen_text(prompt: str, n_tokens_to_generate: int = 40) -> str:
    np.random.seed(42)
    encoder, hparams, params = load_encoder_hparams_and_params()

    n_head = hparams["n_head"]
    ids = list(encoder.encode(prompt))
    generated_ids = []

    for _ in range(n_tokens_to_generate):
        seq_len = len(ids)
        x = params["wte"][ids] + params["wpe"][:seq_len]

        for block in params["blocks"]:
            x = x + mha(layernorm(x, block["ln_1"]["g"], block["ln_1"]["b"]), block["attn"], n_head)
            x = x + ffn(layernorm(x, block["ln_2"]["g"], block["ln_2"]["b"]), block["mlp"])

        x = layernorm(x, params["ln_f"]["g"], params["ln_f"]["b"])
        logits = x @ params["wte"].T
        next_id = int(np.argmax(logits[-1]))

        ids.append(next_id)
        generated_ids.append(next_id)

    return encoder.decode(generated_ids)
