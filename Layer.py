from Neuron import Neuron


class Layer:

    def __init__(self, neurons_in_past_layer, number_of_neurons):
        self.neurons = []
        for i in range(number_of_neurons):
            n = Neuron(neurons_in_past_layer)
            self.neurons.append(n)

    def forward(self, inputs):
        for i in range(len(self.neurons)):
            self.neurons[i].forward(inputs)

    def backprop(self):
        for i in range(len(self.neurons)):
            self.neurons[i].make_box()


    def backprop_first_hidden_layer(self):
