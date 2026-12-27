from Neuron import Neuron


class Layer:

    def __init__(self, neurons_in_past_layer, number_of_neurons):
        self.neurons = []
        for i in range(number_of_neurons):
            n = Neuron(neurons_in_past_layer)
            self.neurons.append(n)
        self.next_layer = next_layer

    def forward(self, inputs):
        for i in range(len(self.neurons)):
            self.neurons[i].forward(inputs)

    def backprop(self, next_layer, past_layer):

        next_layer_boxes = []
        corresponding_weights = []

        for i in range(len(self.neurons)):
            for x in range(len(next_layer.neurons)):
                next_layer_boxes.append(next_layer.neurons[x].box())
                corresponding_weights.append(next_layer.neurons[x].weight[i])
            self.neurons[i].make_box(next_layer_boxes, corresponding_weights)

        for u in range(len(self.neurons)):
            self.neurons[u].make_changes(past_layer.neurons[u])


    def backprop_first_hidden_layer(self, next_layer, input_layer):

        next_layer_boxes = []
        corresponding_weights = []

        for i in range(len(self.neurons)):
            for x in range(len(next_layer.neurons)):
                next_layer_boxes.append(next_layer.neurons[x].box())
                corresponding_weights.append(next_layer.neurons[x].weight[i])
            self.neurons[i].make_box(next_layer_boxes, corresponding_weights)

        for u in range(len(self.neurons)):
            self.neurons[u].make_changes(input_layer)