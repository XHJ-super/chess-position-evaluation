import torch, time
print("torch:", torch.__version__)
print("cuda build:", torch.version.cuda)
print("available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
dev = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(256, 12, 8, 8, device=dev)
m = torch.nn.Sequential(
    torch.nn.Conv2d(12, 32, 3, padding=1), torch.nn.ReLU(),
    torch.nn.Conv2d(32, 64, 3, padding=1), torch.nn.ReLU(),
    torch.nn.Flatten(), torch.nn.Linear(64*64, 1)).to(dev)
opt = torch.optim.Adam(m.parameters())
for _ in range(20):
    loss = m(x).mean(); opt.zero_grad(); loss.backward(); opt.step()
torch.cuda.synchronize(); t = time.time()
for _ in range(100):
    loss = m(x).mean(); opt.zero_grad(); loss.backward(); opt.step()
torch.cuda.synchronize(); dt = time.time() - t
print("samples/s:", round(100*256/dt))
print("epoch(min):", round(687478/(100*256/dt)/60, 2))
