from Layer import Layer
from OutputLayer import OutputLayer
import random

x_train = []
y_train = []

x_test = []
y_test = []

rows = []

with open("wine.csv") as file:
    for row in file:
        parts = row.strip().split(",")
        numbers = []
        for n in parts:
            numbers.append(float(n))
        rows.append(numbers)

random.shuffle(rows)

for row in range(0, int(len(rows) * 0.8)):
    inputs = []
    for number in range(0, 13):
        inputs.append(rows[row][number])
    x_train.append(inputs)
    y_train.append(rows[row][13:])

for row in range(int(len(rows) * 0.8), len(rows)):
    inputs = []
    for number in range(0, 13):
        inputs.append(rows[row][number])
    x_test.append(inputs)
    y_test.append(rows[row][13:])


layers = [Layer(13, 16), Layer(16, 12), Layer(12, 8), OutputLayer(8, 3)]

for i in range(len(layers)):
    if (i == 0):
        layers[i].forward(x_train[0])
    else:
        past_numbers = []
        for neuron in layers[i-1].neurons:
            past_numbers.append(neuron.neuron_number)
        layers[i].forward(past_numbers)

index = layers[len(layers) - 1].get_guess()

if (index == 0):
    print("Guess: Barolo")
elif(index == 1):
    print("Guess: Grignolino")
else:
    print("Guess: Barbera")

index = y_train[0].index(max(y_train[0]))

if (index == 0):
    print("Actual: Barolo")
elif(index == 1):
    print("Actual: Grignolino")
else:
    print("Actual: Barbera")

loss = layers[len(layers) - 1].create_loss(y_train[0])
print("Loss:", loss)

