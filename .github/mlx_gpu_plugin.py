import mlx.core as mx


mx.set_default_device(mx.gpu)
assert mx.default_device() == mx.gpu
print(f"MLX default device: {mx.device_info()}", flush=True)
