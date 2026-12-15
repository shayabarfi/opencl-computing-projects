#include <iostream>
#include <vector>
#include <chrono>
using namespace std;

int main() {
    int N;
    cout << "Enter N: ";
    cin >> N;

    vector<float> a(N), b(N);
    vector<float> add(N), sub(N), mul(N), divv(N);

    for (int i = 0; i < N; i++) {
        a[i] = i + 1;
        b[i] = i + 2;
    }

    auto start = chrono::high_resolution_clock::now();

    for (int i = 0; i < N; i++) {
        add[i] = a[i] + b[i];
        sub[i] = a[i] - b[i];
        mul[i] = a[i] * b[i];
        divv[i] = a[i] / b[i];
    }

    auto end = chrono::high_resolution_clock::now();

    double time_taken =
        chrono::duration_cast<chrono::microseconds>(end - start).count();

    cout << "CPU Time: " << time_taken << " ms\n";


    for (int i = 0; i < 5; i++) {
        cout << add[i] << " ";
    }
    cout << endl;

    return 0;
}