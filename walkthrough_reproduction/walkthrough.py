"""Separate walkthrough reproduction folder.

Replace the illustrative rows below with the exact Sheet 3 walkthrough inputs/code
if your instructor's Sheet 3 uses different values. This file is kept separate
from the independent Wine-dataset task.
"""
from sklearn.tree import DecisionTreeClassifier

# Small illustrative classification input (not the Wine independent task).
X = [[1, 1], [1, 2], [2, 1], [7, 7], [8, 7], [7, 8]]
y = [0, 0, 0, 1, 1, 1]

model = DecisionTreeClassifier(max_depth=2, random_state=42)
model.fit(X, y)
sample = [[1, 1], [8, 8]]
print("Sheet 3 walkthrough-style sample")
print("Inputs:", sample)
print("Predictions:", model.predict(sample).tolist())
