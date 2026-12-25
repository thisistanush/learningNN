import math
import random


class Neuron:

    def __init__(self, neurons_in_past_layer):
        self.neuron_number = 0
        self.weights = []
        self.bias = 0
        for i in range(neurons_in_past_layer):
            self.weights.append(random.gauss(0, math.sqrt(2 / neurons_in_past_layer)))

    @staticmethod
    def sigmoid(z):
        return 1 / (1 + math.exp(-z))

    def forward(self, inputs):
        num = 0
        for i in range(len(inputs)):
            num += self.weights[i] * inputs[i]
        num += self.bias
        self.neuron_number = self.sigmoid(num)
        return self.neuron_number