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

    def backprop(self, next_layer):

        for i in range(len(self.neurons)):
            next_layer_boxes = []
            corresponding_weights = []
            for x in range(len(next_layer.neurons)):
                next_layer_boxes.append(next_layer.neurons[x].box)
                corresponding_weights.append(next_layer.neurons[x].weights[i])
            self.neurons[i].make_box(next_layer_boxes, corresponding_weights)
            self.neurons[i].make_changes()

    def apply_changes(self, lr):
        for neuron in self.neurons:
            neuron.apply_changes(lr)