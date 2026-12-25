from Neuron import Neuron


class Layer:

    def __init__(self, neurons_in_past_layer, number_of_neurons):
        self.neurons = []
        for i in range(number_of_neurons):
            n = Neuron(neurons_in_past_layer)
            self.neurons.append(n)

    def forward(self, inputs):
        outputs = []
        for i in range(len(self.neurons)):
            outputs.append(self.neurons[i].forward(inputs))
        return outputs