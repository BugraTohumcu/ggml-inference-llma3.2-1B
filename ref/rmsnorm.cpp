#include <cmath>
#include <iostream>

using namespace std;


float* rms(float* x, float* gamma, float* out, float eps, int n_hidden){

    // rms = sqrt(mean(x^2) + e)

    // square sum
    float sum = 0;
    for(int i = 0; i < n_hidden; i++){
        sum += x[i] * x[i];
    }

    // mean
    float mean = sum / n_hidden;

    // it speeds up computation 
    float scale = 1.0f / sqrt(mean + eps);

    // normalize 
    // y = x / rms(x) * gamma
    for(int i = 0; i < n_hidden; i++){
        out[i] = x[i] * scale * gamma[i];
    }    

    return out;
}


int main(){
    constexpr int n_hidden = 4;

    float x[n_hidden]     = {1.0f, 2.0f, 3.0f, 4.0f};
    float gamma[n_hidden] = {1.0f, 1.0f, 1.0f, 1.0f};
    float out[n_hidden]   = {};

    float eps = 1e-5f;

    rms(x, gamma, out, eps, n_hidden);

    for(int i = 0; i < n_hidden; i++){
        std::cout << out[i] << " ";
    }

    return 0;
}