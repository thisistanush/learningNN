import random

x_train = []
y_train = []

x_test = []
y_test = []

rows = []

with open("tumors.csv") as file:
    for row in file:
        parts = row.strip().split(",")
        numbers = []
        for n in parts:
            numbers.append(float(n))
        rows.append(numbers)

for row in range(0, int(len(rows) * 0.8)):
    inputs = []
    for number in range(0, 30):
        inputs.append(rows[row][number])
    x_train.append(inputs)
    y_train.append(rows[row][30])

for row in range(int(len(rows) * 0.8), len(rows)):
    inputs = []
    for number in range(0, 30):
        inputs.append(rows[row][number])
    x_test.append(inputs)
    y_test.append(rows[row][30])


