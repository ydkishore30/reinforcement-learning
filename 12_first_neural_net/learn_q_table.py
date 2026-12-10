"""First neural network: learn the corridor Q-table, then ask about states it never saw."""

import torch
from torch import nn

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

# The corridor Q-table (γ = 0.9) for the best policy. Columns: [Q(left), Q(right)]
states = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]], device=device)
q_table = torch.tensor([[-10.00,  3.12],
                        [  1.81,  4.58],
                        [  3.12,  6.20],
                        [  4.58,  8.00],
                        [  6.20, 10.00]], device=device)

# The network: 1 number in (position) -> 2 numbers out (Q for left, Q for right)
net = nn.Sequential(
    nn.Linear(1, 32), nn.ReLU(),
    nn.Linear(32, 32), nn.ReLU(),
    nn.Linear(32, 2),
).to(device)

optimizer = torch.optim.Adam(net.parameters(), lr=0.01)   # lr = α
loss_fn = nn.MSELoss()                                     # mean of (target - pred)²

print("\nTraining:")
for step in range(2001):
    pred = net(states / 6.0)            # ask the network (input scaled to 0..1)
    loss = loss_fn(pred, q_table)       # how wrong is it?
    optimizer.zero_grad()
    loss.backward()                     # which way should each weight move?
    optimizer.step()                    # move them a little
    if step % 400 == 0:
        print(f"  step {step:4d}   loss = {loss.item():8.4f}")

print("\nTable vs network:")
with torch.no_grad():
    for s in [1.0, 2.0, 3.0, 4.0, 5.0]:
        q = net(torch.tensor([[s / 6.0]], device=device))[0]
        row = q_table[int(s) - 1]
        print(f"  state {s}: table = [{row[0]:6.2f}, {row[1]:6.2f}]   "
              f"network = [{q[0]:6.2f}, {q[1]:6.2f}]")

    print("\nStates the network NEVER saw (a table has no row for these!):")
    for s in [2.5, 3.5, 4.5]:
        q = net(torch.tensor([[s / 6.0]], device=device))[0]
        action = "right" if q[1] > q[0] else "left"
        print(f"  state {s}: network = [{q[0]:6.2f}, {q[1]:6.2f}]  -> go {action}")