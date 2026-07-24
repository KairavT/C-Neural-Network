#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

double sigmoid(double x) { 
    return 1.0 / (1.0 + exp(-x)); 
}

double sigmoid_derivative(double x) { 
    return x * (1.0 - x); 
}

int main() {
    srand(time(NULL));

    double inputs[4][2] = {
        {0.0, 0.0}, 
        {0.0, 1.0}, 
        {1.0, 0.0}, 
        {1.0, 1.0}
    };
    double targets[4] = {0.0, 1.0, 1.0, 0.0};

    double w_hidden[2][2];
    double b_hidden[2];
    double w_output[2];
    double b_output;

    for (int i = 0; i < 2; i++) {
        b_hidden[i] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
        for (int j = 0; j < 2; j++) {
            w_hidden[i][j] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
        }
    }
    b_output = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
    for (int j = 0; j < 2; j++) {
        w_output[j] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
    }

    double lr = 0.5;

    for (int epoch = 0; epoch < 60000; epoch++) {
        for (int sample = 0; sample < 4; sample++) {
            
            double h_input[2] = {0.0, 0.0};
            double h_output[2] = {0.0, 0.0};
            for (int i = 0; i < 2; i++) {
                h_input[i] = b_hidden[i];
                for (int j = 0; j < 2; j++) {
                    h_input[i] += inputs[sample][j] * w_hidden[i][j];
                }
                h_output[i] = sigmoid(h_input[i]);
            }

            double o_input = b_output;
            for (int j = 0; j < 2; j++) {
                o_input += h_output[j] * w_output[j];
            }
            double prediction = sigmoid(o_input);

            double out_error = targets[sample] - prediction;
            double out_gradient = out_error * sigmoid_derivative(prediction);

            double hid_error[2] = {0.0, 0.0};
            double hid_gradient[2] = {0.0, 0.0};
            for (int i = 0; i < 2; i++) {
                hid_error[i] = out_gradient * w_output[i];
                hid_gradient[i] = hid_error[i] * sigmoid_derivative(h_output[i]);
            }

            b_output += lr * out_gradient;
            for (int j = 0; j < 2; j++) {
                w_output[j] += lr * out_gradient * h_output[j];
            }

            for (int i = 0; i < 2; i++) {
                b_hidden[i] += lr * hid_gradient[i];
                for (int j = 0; j < 2; j++) {
                    w_hidden[i][j] += lr * hid_gradient[i] * inputs[sample][j];
                }
            }
        }
    }

    printf("--- Evaluation Matrix ---\n");
    for (int s = 0; s < 4; s++) {
        double h[2];
        for (int i = 0; i < 2; i++) {
            h[i] = b_hidden[i] + inputs[s][0] * w_hidden[i][0] + inputs[s][1] * w_hidden[i][1];
            h[i] = sigmoid(h[i]);
        }
        double out = b_output + h[0] * w_output[0] + h[1] * w_output[1];
        out = sigmoid(out);
        printf("In: [%.0f, %.0f] -> Target: %.0f -> Predicted: %f\n", 
               inputs[s][0], inputs[s][1], targets[s], out);
    }

    return 0;
}
