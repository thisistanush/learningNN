from Layer import Layer
import math


class OutputLayer(Layer):

    def __init__(self, neurons_in_past_layer, number_of_neurons):
        super().__init__(neurons_in_past_layer, number_of_neurons)
        self.loss = 0

    def get_guess(self):
        predicted = []
        for neuron in self.neurons:
            predicted.append(neuron.neuron_number)
        return predicted.index(max(predicted))

    def create_loss(self, actual):
        self.loss = 0
        for i in range(len(actual)):
            self.loss += (self.neurons[i].neuron_number - actual[i]) ** 2
        return self.loss

    def softmax(logits):
        if len(logits) == 0:
            return []

        max_logit = logits[0]
        for x in logits:
            if x > max_logit:
                max_logit = x

        exps = []
        for x in logits:
            shifted = x - max_logit
            exp_val = math.exp(shifted)
            exps.append(exp_val)

        total = 0.0
        for exp_val in exps:
            total = total + exp_val

        probs = []
        for exp_val in exps:
            prob = exp_val / total
            probs.append(prob)

        return probs

    def backprop(self, actual):
        for i in range(len(self.neurons)):
            self.neurons[i].make_box_for_output_layer(actual[i])
            self.neurons[i].make_changes()





