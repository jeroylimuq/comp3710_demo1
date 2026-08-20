import torch
import numpy as np

# Device configuration: use GPU if available, else CPU. Same pattern as Mandelbrot/Julia files.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


angles = torch.tensor([90, 210, 330, 90], dtype=torch.float32) * (np.pi / 180)  # degrees -> radians
points = torch.complex(torch.cos(angles), torch.sin(angles))  # (cos, sin) = point on unit circle
points = points.to(device)

# A -60 degree rotation, expressed as a complex number (cos(-60deg) + i*sin(-60deg)).
# Multiplying any complex number by this spins it -60 degrees around the origin, without
rotation = torch.tensor(complex(np.cos(-np.pi / 3), np.sin(-np.pi / 3)), dtype=torch.complex64).to(device)


def koch_step(points):
    """Replace every edge with 4 edges, all edges at once."""

    p0 = points[:-1]   # start of each edge  
    p1 = points[1:]    # end of each edge    

    a = p0                              # left endpoint of edge
    b = p0 + (p1 - p0) / 3              # point 1/3 of the way 
    c = p0 + 2 * (p1 - p0) / 3          # point 2/3 of the way 
    peak = b + (c - b) * rotation

    # Aligns the different points together so it can be traced through
    new_points = torch.stack([a, b, peak, c], dim=1).reshape(-1)

    # connect the last part 
    return torch.cat([new_points, points[-1:]])


# affects every edge in parallel
for i in range(5):
    points = koch_step(points)

import matplotlib.pyplot as plt

pts = points.cpu().numpy()
plt.figure(figsize=(8, 8))
plt.plot(pts.real, pts.imag, color='blue', linewidth=0.8)
plt.axis('equal')  
plt.axis('off')
plt.tight_layout()
plt.show()
