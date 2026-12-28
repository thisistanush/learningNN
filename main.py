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

def forward(inputs):
    for i in range(len(layers)):
        if (i == 0):
            layers[i].forward(inputs)
        else:
            past_numbers = []
            for neuron in layers[i-1].neurons:
                past_numbers.append(neuron.neuron_number)
            layers[i].forward(past_numbers)


def backprop(actual):
    layers[3].backprop(actual)
    for i in range(2, -1, -1):
        layers[i].backprop(layers[i+1])


def apply_changes(lr):
    for layer in layers:
        layer.apply_changes(lr)


forward(x_train[0])
print("Loss before:", layers[3].create_loss(y_train[0]))

backprop(y_train[0])
apply_changes(0.01)

forward(x_train[0])
print("Loss after:", layers[3].create_loss(y_train[0]))

epochs = 100
lr = 0.001

for epoch in range(epochs):
    total_loss = 0
    for i in range(len(x_train)):
        forward(x_train[i])
        total_loss += layers[len(layers) - 1].create_loss(y_train[i])
        backprop(y_train[i])
        apply_changes(lr)
    if (epoch % 10 == 0):
        print("Epoch", epoch, "average loss:", total_loss / len(x_train))

correct = 0
for i in range(len(x_test)):
    forward(x_test[i])
    if (layers[3].get_guess() == y_test[i].index(1)):
        correct += 1

print("Test accuracy:", correct, "/", len(x_test), "=", correct / len(x_test) * 100, "%")

