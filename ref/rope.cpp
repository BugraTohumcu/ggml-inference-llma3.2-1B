#include <iostream>
#include <cmath>

using namespace std;

void rope_cpu(
    float* x,
    int head_dim,
    int pos,
    float freq_base
){  
    for(int i = 0; i < head_dim / 2; i++){
        float freq = pow(freq_base,  -2.0f * i /head_dim);

        float theta =  pos * freq;

        float s = sin(theta);
        float c = cos(theta);

        float x0 = x[2*i];
        float x1 = x[2*i +1];

        // vector rotation

        // x0 = x0 * cos(theta) - x1* sin(theta)
        x[2*i] = x0 * c - x1* s;

        // x1 = x0* sin(theta) + x1*cos(theta)
        x[2*i + 1] = x0*s + x1*c;
    }
}

int main(){

    float x[] = {
         1.0f, 0.0f,
         0.0f, 1.0f,
         3.0f, 4.0f,
        -2.0f, 1.0f
    };

    int head_dim = 8;
    int pos = 0;
    float freq_base = 500000.0f;

    rope_cpu(x, head_dim, pos, freq_base);

    cout << fixed;
    cout.precision(6);

    for(int i = 0; i < head_dim / 2; i++){
        cout << "Pair " << i << ": "
             << x[2*i] << " "
             << x[2*i+1] << endl;
    }

    return 0;
}