"""
fragile_train.py: a training loop the way it is often written first.

It works until the machine goes. It is here as a target for the audit, so read
it with the audit instead of running it (it writes to Colab's own disk):

    perennial-audit examples/fragile_train.py

The same job, built to survive, is pytorch_reference.py next to this file.
"""
import torch

torch.manual_seed(0)
X = torch.randn(640, 16)
y = X @ torch.randn(16, 1)

model = torch.nn.Linear(16, 1)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10)

for epoch in range(30):
    loss = ((model(X) - y) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()
    torch.save(model.state_dict(), "/content/checkpoints/model.pt")
    print(f"epoch {epoch + 1}  loss {loss.item():.4f}")
