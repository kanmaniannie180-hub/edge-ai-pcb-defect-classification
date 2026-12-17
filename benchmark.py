import time
import torch

from model import create_model

import config

model = create_model()

checkpoint = torch.load(
    config.BEST_MODEL_PATH,
    map_location=config.DEVICE
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

dummy = torch.randn(
    1,
    3,
    config.IMAGE_SIZE,
    config.IMAGE_SIZE
).to(config.DEVICE)

# Warmup
for _ in range(20):
    _ = model(dummy)

torch.cuda.synchronize()

start = time.time()

runs = 100

for _ in range(runs):
    _ = model(dummy)

torch.cuda.synchronize()

end = time.time()

latency = (end-start)/runs

fps = 1/latency

with open("inference_benchmark.txt","w") as f:

    f.write(f"Average Latency : {latency*1000:.2f} ms\n")
    f.write(f"FPS : {fps:.2f}\n")

print(f"Latency : {latency*1000:.2f} ms")
print(f"FPS : {fps:.2f}")