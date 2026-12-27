import math
import random


class Neuron:

    def __init__(self, neurons_in_past_layer):
        self.neuron_number = 0
        self.weights = []
        self.bias = 0
        for i in range(neurons_in_past_layer):
            self.weights.append(random.gauss(0, math.sqrt(2 / neurons_in_past_layer)))

        self.inputs = []
        self.box = 0
        self.change_amount = []
        self.bias_change = 0

    @staticmethod
    def relu(z):
        return max(0, z)

    @staticmethod
    def reluDirivative(z):
        if(z > 0):
            return 1
        else:
            return 0

    def forward(self, inputs):
        self.inputs = inputs
        num = 0
        for i in range(len(inputs)):
            num += self.weights[i] * inputs[i]
        num += self.bias
        self.neuron_number = self.relu(num)
        return self.neuron_number

    def make_box_for_output_layer(self, answer):
        self.box = 2 * (self.neuron_number - answer) * self.reluDirivative(self.neuron_number)

    def make_box(self, next_layer_boxes, corresponding_weights):
        self.box = 0
        for i in range (len(next_layer_boxes)):
            self.box += next_layer_boxes[i] * corresponding_weights[i]
        self.box *= self.reluDirivative(self.neuron_number)

    def make_changes(self):
        self.change_amount.clear()
        for i in range(len(self.weights)):
            self.change_amount.append(self.box * self.inputs[i])
        self.bias_change = self.box

    def apply_changes(self, lr):
        for i in range(len(self.weights)):
            self.weights[i] -= lr * self.change_amount[i]
        self.bias -= lr * self.bias_change