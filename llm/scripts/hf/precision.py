params = 494_000_000  # Qwen2.5-0.5B from Step 1

for name, bytes_per_weight in [("FP32", 4), ("FP16", 2), ("8-bit", 1), ("4-bit", 0.5)]:
    gb = params * bytes_per_weight / 1e9
    print(f"{name:6} -> {gb:.2f} GB")