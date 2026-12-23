"""Synchronize the policy before the next rollout."""


def change_weights(llm, path):
    fp = str(path)

    def install(m):
        import torch
        from safetensors import safe_open

        with torch.no_grad(), safe_open(fp, framework="pt", device="cpu") as f:
            assert len(f.keys()) == 310
            loaded = m.load_weights((k, f.get_tensor(k).bfloat16()) for k in f.keys())
            torch.cuda.synchronize()
            return [
                len(loaded),
                len(list(m.named_parameters())),
                sorted(set(dict(m.named_parameters())) - loaded)[:4],
            ]

    v = llm.apply_model(install)
    assert v and v[0][0] == v[0][1] and not v[0][2], v
    print("model loaded", v, flush=True)
