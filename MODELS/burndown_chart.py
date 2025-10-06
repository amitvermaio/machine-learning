import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

# Data from the image
sprints = ["Sprint 0", "Sprint 1", "Sprint 2", "Sprint 3", "Sprint 4", "Sprint 5", "Sprint 6"]
story_points = [300, 250, 200, 120, 60, 25, 0]

# Plotting the burndown chart
plt.figure(figsize=(8, 5))
plt.plot(sprints, story_points, marker='o', linestyle='-', color='red', label="Actual Progress")

# Ideal line (straight line from start to 0)
ideal_points = [300 - (300/6)*i for i in range(7)]
plt.plot(sprints, ideal_points, linestyle='--', color='blue', label="Ideal Progress")

# Labels and title
plt.title("Burndown Chart (Sprint 0 to 6)")
plt.xlabel("Sprints")
plt.ylabel("Story Points Remaining")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()

plt.show()